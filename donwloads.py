
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
import os
import aiml
import glob
from neo4j import GraphDatabase
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import nltk
from nltk import word_tokenize, pos_tag
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import wordnet

app = Flask(__name__)
app.config['SECRET_KEY'] = 'a_very_long_and_secure_random_string_for_flask_security'
app.secret_key = app.config['SECRET_KEY']

URI = "bolt://127.0.0.1:7687"
USER = "neo4j"
PASSWORD = "custom123"

driver = None
try:
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    driver.verify_connectivity()
    print("✅ Neo4j database connected successfully.")
except Exception as e:
    print(f"❌ Error connecting to Neo4j: {e}")
    driver = None
import atexit


@atexit.register
def shutdown():
    if driver:
        driver.close()
        print("Neo4j driver closed")


# @app.teardown_appcontext
# def close_neo4j_driver(exception=None):
#     global driver
#     if driver:
#         driver.close()

BRAIN_FILE = "./pretrained_model/aiml_pretrained_model.dump"
k = aiml.Kernel()
files = glob.glob("./data/*.aiml")
for f in files:
    try:
        k.learn(f)
    except Exception as e:
        print(f"Warning: Could not load AIML file {f}")

sia = SentimentIntensityAnalyzer()


def nlp_analyze(text):
    tokens = word_tokenize(text)
    pos = pos_tag(tokens)

    sentiment_score = sia.polarity_scores(text)['compound']
    if sentiment_score >= 0.05:
        sentiment = "positive"
    elif sentiment_score <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    if text.endswith("?"):
        sentence_type = "question"
    elif text.endswith("!"):
        sentence_type = "exclamation"
    else:
        sentence_type = "statement"

    return {
        "tokens": tokens,
        "pos": pos,
        "sentiment": sentiment,
        "sentence_type": sentence_type
    }


def smart_definition(term, user_level="normal"):
    syns = wordnet.synsets(term)
    if not syns:
        return f"I couldn’t find a clear meaning for '{term}'."

    simple = syns[0].definition()
    examples = syns[0].examples()

    response = f"Simple meaning:\n{simple}"

    if examples:
        response += f"\n\nExample:\n{examples[0]}"

    if user_level == "technical":
        response += "\n\nTechnical note:\nThis term is commonly used in professional and academic contexts."

    return response


def create_user_node(tx, username, email, password_hash):
    query = "CREATE (u:User {username: $username, email: $email, password_hash: $password_hash, created_at: $created_at}) RETURN u"
    tx.run(query, username=username, email=email, password_hash=password_hash, created_at=datetime.now().isoformat())


def find_user_by_username_or_email(tx, identifier):
    query = "MATCH (u:User) WHERE u.username = $identifier OR u.email = $identifier RETURN u.username AS username, u.email AS email, u.password_hash AS password_hash"
    result = tx.run(query, identifier=identifier).single()
    return result


def get_user_for_login(tx, username):
    query = "MATCH (u:User) WHERE u.username = $username RETURN u.username AS username, u.email AS email, u.password_hash AS password_hash"
    result = tx.run(query, username=username).single()
    return result


def save_chat_history(tx, username, message, sender, timestamp):
    query = """
    MATCH (u:User {username: $username})
    CREATE (m:Message {text: $message, sender: $sender, timestamp: $timestamp})
    CREATE (u)-[:SENT]->(m)
    """
    tx.run(query, username=username, message=message, sender=sender, timestamp=timestamp)


def get_chat_history(tx, username, limit=50):
    query = """
    MATCH (u:User {username: $username})-[:SENT]->(m:Message)
    RETURN m.text AS text, m.sender AS sender, m.timestamp AS timestamp
    ORDER BY m.timestamp DESC
    LIMIT $limit
    """
    result = tx.run(query, username=username, limit=limit)
    return [dict(record) for record in result]


@app.route("/", methods=['GET', 'POST'])
def home():
    if session.get('logged_in'):
        return render_template("home.html")

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if not username or not password:
            flash('⚠️ Please enter both username and password.', 'error')
            return redirect(url_for('home'))

        if not driver:
            flash('❌ Database connection is not available. Please try again later.', 'error')
            return redirect(url_for('home'))

        try:
            with driver.session() as session_db:
                user_record = session_db.execute_read(get_user_for_login, username=username)

                if not user_record:
                    flash(f'❌ User "{username}" not found. Please sign up first!', 'error')
                    return redirect(url_for('home'))

                if check_password_hash(user_record['password_hash'], password):
                    session['logged_in'] = True
                    session['username'] = username
                    session['email'] = user_record['email']
                    flash(f'🎉 Welcome back, {username}!', 'success')
                    return redirect(url_for('home'))
                else:
                    flash(f'❌ Incorrect password for user "{username}". Please try again.', 'error')
                    return redirect(url_for('home'))

        except Exception as e:
            flash(f'❌ Database error: {str(e)}', 'error')
            return redirect(url_for('home'))

    return render_template("home.html")


@app.route('/register', methods=['GET', 'POST'])
def register_page():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')

        if not username or not email or not password:
            flash('⚠️ All fields are required!', 'error')
            return redirect(url_for('register_page'))

        if len(password) < 6:
            flash('⚠️ Password must be at least 6 characters long!', 'error')
            return redirect(url_for('register_page'))

        if not driver:
            flash('❌ Database connection is not available. Cannot register user.', 'error')
            return redirect(url_for('register_page'))

        try:
            with driver.session() as session_db:
                existing_user = session_db.execute_read(find_user_by_username_or_email, identifier=username)

                if existing_user:
                    flash(f'❌ Username "{username}" already exists. Please choose a different one.', 'error')
                    return redirect(url_for('register_page'))

                existing_email = session_db.execute_read(find_user_by_username_or_email, identifier=email)

                if existing_email:
                    flash(f'❌ Email "{email}" is already registered. Please use a different email.', 'error')
                    return redirect(url_for('register_page'))

                password_hash = generate_password_hash(password)
                session_db.execute_write(create_user_node, username=username, email=email, password_hash=password_hash)

                flash(f'✅ Account created successfully for "{username}"! Please log in.', 'success')
                return redirect(url_for('home'))

        except Exception as e:
            print(f"Registration error: {e}")
            flash(f'❌ Registration failed: {str(e)}', 'error')
            return redirect(url_for('register_page'))

    return render_template('signup.html')


@app.route('/logout')
def logout():
    username = session.get('username', 'User')
    session.pop('logged_in', None)
    session.pop('username', None)
    session.pop('email', None)
    flash(f'👋 Goodbye {username}! You have been logged out.', 'success')
    return redirect(url_for('home'))


@app.route("/get")
def get_bot_response():
    if not session.get('logged_in'):
        return str("Please log in to chat with the bot.")

    query = request.args.get('msg')
    if not query:
        return str("Please enter a message.")

    username = session.get('username', 'User')
    email = session.get('email', '')

    # Handle special queries about user info
    query_lower = query.lower()
    if 'my name' in query_lower or 'who am i' in query_lower:
        response = f"Your name is {username}!"
    elif 'my email' in query_lower or 'my gmail' in query_lower:
        response = f"Your email is {email}"
    elif 'about me' in query_lower or 'my info' in query_lower:
        response = f"Your username is {username} and your email is {email}"
    else:
        # 🔍 NLP ANALYSIS
        analysis = nlp_analyze(query)
        k.respond(query)
        # 🧠 Pass NLP context to AIML
        k.setPredicate("sentiment", analysis["sentiment"])
        k.setPredicate("sentence_type", analysis["sentence_type"])
        k.setPredicate("tokens", str(analysis["tokens"]))
        k.setPredicate("pos_tags", str(analysis["pos"]))

        query_lower = query.lower()

        # 🧠 INTENT ROUTING
        if query_lower.startswith("define") \
                or query_lower.startswith("what is") \
                or query_lower.startswith("explain") \
                or query_lower.startswith("tell me about"):

            term = query_lower.replace("what is", "") \
                .replace("define", "") \
                .replace("explain", "") \
                .replace("tell me about", "") \
                .strip()
            k.respond(query)
            definition_text = smart_definition(term)
            k.setPredicate("definition", definition_text)
            response = k.respond(query)

        else:
            # 🧠 Normal AIML flow
            response = k.respond(query)

        # 🛑 Fallback safety
        if not response:
            response = "I’m not sure how to respond. Can you rephrase?"

    # Save chat history
    try:
        if driver:
            with driver.session() as session_db:
                timestamp = datetime.now().isoformat()
                session_db.execute_write(save_chat_history, username, query, 'user', timestamp)
                session_db.execute_write(save_chat_history, username, response, 'bot', timestamp)
    except Exception as e:
        print(f"Error saving chat: {e}")

    return str(response)


@app.route("/history")
def get_history():
    if not session.get('logged_in'):
        return jsonify([])

    username = session.get('username')
    try:
        if driver:
            with driver.session() as session_db:
                history = session_db.execute_read(get_chat_history, username)
                return jsonify(history)
    except Exception as e:
        print(f"Error fetching history: {e}")

    return jsonify([])


if __name__ == "__main__":
    HOST = '0.0.0.0'
    PORT = '5000'
    print("=" * 60)
    print("🚀 Yone has been Started!")
    print(f"🔗 Open: http://127.0.0.1:{PORT}/")
    print("=" * 60)
    app.run(host=HOST, port=PORT, debug=True)