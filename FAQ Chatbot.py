import spacy
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import gradio as gr

# STEP 1: FAQ Dataset
faqs = [
    {"question": "How can I reset my password?",
     "answer": "You can reset your password from the Account Settings page."},

    {"question": "What is the refund policy?",
     "answer": "Refunds are available within 30 days of purchase. Please contact support for assistance."},

    {"question": "How do I contact customer support?",
     "answer": "You can reach our support team via email at support@example.com or live chat on our website."},

    {"question": "Do you offer international shipping?",
     "answer": "Yes, we offer worldwide shipping. Delivery times vary by region."},

    {"question": "How can I track my order?",
     "answer": "Once your order ships, you will receive an email with a tracking link."},

    {"question": "Can I change my delivery address?",
     "answer": "Yes, you can change your delivery address before the order ships by updating it in your profile."},

    {"question": "What payment methods do you accept?",
     "answer": "We accept all major credit cards, PayPal, and digital wallets."}
]

# STEP 2: NLP Setup
print("Loading SpaCy model... please wait")
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    print("Downloading 'en_core_web_md' model (this may take a moment)...")
    nlp = spacy.load("en_core_web_md")

def preprocess(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

processed_faqs = [preprocess(faq["question"]) for faq in faqs]
faq_vectors = [nlp(text).vector for text in processed_faqs]

# STEP 3: Matching Logic
def get_best_match(user_input):
    processed_input = preprocess(user_input)
    if not processed_input.strip():
        user_vector = np.zeros(300)
    else:
        user_vector = nlp(processed_input).vector
    if not faq_vectors or user_vector.shape != faq_vectors[0].shape:
        return "System error: Vector dimensions mismatch."
    similarities = cosine_similarity([user_vector], faq_vectors)
    best_idx = int(np.argmax(similarities))
    score = similarities[0][best_idx]
    if score < 0.6:
        return "Sorry, I am not sure about that. Could you rephrase your question?"
    return faqs[best_idx]["answer"]

# STEP 4: Chat Logic
def chatbot(message, history):
    response = get_best_match(message)
    history.append((message, response))
    return history, history

# STEP 5: Gradio Dark-Themed Layout 
dark_css = """
body {
    background-color: #0d1117; 
    color: #c9d1d9; 
    font-family: 'Inter', sans-serif;
    min-height: 100vh;
    margin: 0;
    padding: 0;
}

/* Main Gradio Container Styling */
.gradio-container {
    width: 100% !important; 
    max-width: none !important; 
    margin: 0 !important; 
    padding: 30px 5% !important; 
    min-height: 100vh; 
    background-color: #0d1117 !important; 
    border-radius: 0; 
    box-shadow: none; 
}

/* Chatbot Area Styling */
#chatbot {
    /* Use dynamic height for full-screen chat experience */
    height: calc(100vh - 250px); 
    overflow: auto;
    background-color: #0d1117; 
    border-radius: 12px;
    border: 1px solid #30363d;
    padding: 10px;
}

.message-wrap, .message {
    background-color: transparent !important;
}

/* BOT message – distinct background for clear contrast */
.message.bot {
    background-color: #ADD8E6 !important;
    color: #000000 !important; 
    font-weight: 500 !important;
    filter: none !important;
    opacity: 1 !important;
    border-radius: 12px 12px 12px 0px !important; 
    border: none !important; 
    box-shadow: none !important; 
}

/* USER message – accent color for input */
.message.user {
    background-color: #ADD8E6 !important; 
    color: #000000 !important; 
    font-weight: 600 !important;
    filter: none !important;
    opacity: 1 !important;
    border-radius: 12px 12px 0px 12px !important;
    border: none !important; 
    box-shadow: none !important; 
}

/* Textbox Input Area Styling */
input[type="text"], textarea {
    background-color: #21262d !important;
    border: 1px solid #30363d !important;
    color: #c9d1d9 !important;
    border-radius: 8px !important;
    padding: 10px !important;
}

/* Button Styling (Clear Button) */
.gradio-container button {
    background-color: #ADD8E6 !important; 
    color: #000000 !important;
    font-weight: bold !important;
    border-radius: 8px !important;
    transition: background-color 0.2s;
}
.gradio-container button:hover {
    background-color: #8b949e !important; 
}

footer {visibility: hidden;}
"""
with gr.Blocks(theme=gr.themes.Base(), css=dark_css) as demo:
    # App Header
    gr.HTML("""
    <div style="text-align:center; padding: 10px 0; margin-bottom: 20px;">
        <h1 style="color:#FFFFFF; font-size: 2.5em; font-weight: 800;">
            <span style="font-size: 1.5em;"></span> FAQ Chatbot
        </h1>
        <p style="color:#8b949e; margin-top: 5px; font-size: 1.1em;">
            Ask me anything about our product or service — I will find the best matching answer.
        </p>
    </div>
    """)
    # Chatbot Component
    chatbot_ui = gr.Chatbot(
        label="FAQ Assistant",
        elem_id="chatbot",
        bubble_full_width=False,
        show_label=False,
        layout="panel"
    )
    # Input Row
    with gr.Row(scale=1):
        # Input Textbox
        msg = gr.Textbox(
            placeholder="E.g., 'How do I get my money back?' or 'payment options'",
            show_label=False,
            scale=8,
            autofocus=True
        )
        clear = gr.Button("Clear Chat", scale=2, variant="secondary")
    msg.submit(chatbot, [msg, chatbot_ui], [chatbot_ui, chatbot_ui], queue=False)
    clear.click(lambda: None, None, chatbot_ui, queue=False)
    # Footer
    gr.HTML("""
    <p style='text-align:center; font-size:0.85em; color:#444; margin-top:20px;'>
        Built with SpaCy & Gradio • Similarity Threshold: 0.6
    </p>
    """)

# STEP 6: Launch App
if __name__ == "__main__":
    demo.launch()