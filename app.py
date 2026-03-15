import streamlit as st
import nltk
import string
import matplotlib.pyplot as plt
from collections import Counter
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from textblob import TextBlob

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

st.set_page_config(page_title="English Text Analyzer", layout="wide")

st.title("📘 English Text Tokenizer & Sentiment Analyzer")
st.write("NLP Based Text Processing System")

# ---------------- INPUT SECTION ----------------

input_option = st.radio("Choose Input Method:", ["Type Text", "Upload File"])

text = ""

if input_option == "Type Text":
    text = st.text_area("Enter English Text:", height=250)

elif input_option == "Upload File":
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
    if uploaded_file is not None:
        text = uploaded_file.read().decode("utf-8")
        st.text_area("File Content:", text, height=250)

# ---------------- PROCESS BUTTON ----------------

if st.button("Analyze Text"):

    if text.strip() == "":
        st.warning("Please enter or upload text.")
    else:

        # Sentence Tokenization
        sentences = sent_tokenize(text)
        total_sentences = len(sentences)

        # Word Tokenization
        words = word_tokenize(text)

        # Remove punctuation
        words = [word for word in words if word not in string.punctuation]

        # Convert to lowercase
        words = [word.lower() for word in words]

        # Remove stopwords
        stop_words = set(stopwords.words("english"))
        filtered_words = [word for word in words if word not in stop_words]
        from nltk.corpus import wordnet
        from spellchecker import SpellChecker
        spell = SpellChecker()
        # Detect invalid words
        invalid_words = [word for word in filtered_words if not wordnet.synsets(word)]
        # Suggest corrections
        suggestions = {word: spell.correction(word) for word in invalid_words}
        # Display in Streamlit
        if invalid_words:
            st.subheader("⚠️ Invalid / Unknown Words")
            for word in invalid_words:
                st.write(f"❌ {word} → Suggested: {suggestions[word]}")
        total_words = len(filtered_words)
        unique_words = len(set(filtered_words))

        # Word Frequency
        word_freq = Counter(filtered_words)
        most_common = word_freq.most_common(10)

        # Average word length
        avg_word_length = sum(len(word) for word in filtered_words) / total_words

        longest_word = max(filtered_words, key=len)
        shortest_word = min(filtered_words, key=len)

        # ---------------- SENTIMENT ANALYSIS ----------------

        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        if polarity > 0:
            sentiment = "Positive 😊"
        elif polarity < 0:
            sentiment = "Negative 😞"
        else:
            sentiment = "Neutral 😐"

        # ---------------- DISPLAY RESULTS ----------------

        st.subheader("📊 Text Statistics")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Total Sentences:", total_sentences)
            st.write("Total Words:", total_words)
            st.write("Unique Words:", unique_words)
            st.write("Average Word Length:", round(avg_word_length, 2))

        with col2:
            st.write("Longest Word:", longest_word)
            st.write("Shortest Word:", shortest_word)
            st.write("Sentiment:", sentiment)
            st.write("Polarity Score:", round(polarity, 2))
            st.write("Subjectivity Score:", round(subjectivity, 2))

        # ---------------- WORD FREQUENCY ----------------

        st.subheader("🔤 Top 10 Frequent Words")

        for word, freq in most_common:
            st.write(f"{word} : {freq}")

        # ---------------- GRAPH ----------------

        st.subheader("📈 Word Frequency Graph")

        words_plot = [word for word, freq in most_common]
        freq_plot = [freq for word, freq in most_common]

        plt.figure()
        plt.bar(words_plot, freq_plot)
        plt.xticks(rotation=45)
        st.pyplot(plt)
