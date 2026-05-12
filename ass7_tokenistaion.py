import nltk
from nltk.tokenize import sent_tokenize
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import re

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('punkt_tab')

text = "Tokenization is the first step in text analytics. The process of breaking down text paragraphs into smaller chunks such as words or sentence is called tokenization."

# Define stop words here
stop_words = set(stopwords.words("english"))

choice = 1

while(choice != 9):

    print("\n1.Sentence Tokenization")
    print("2.Word Tokenization")
    print("3.Print Stop Words")
    print("4.Remove non alphabetic chars from sentence")
    print("5.Stemming")
    print("6.Lemmatization")
    print("7.POS tagging")
    print("8.Remove stop words from text")
    print("9.Exit")

    choice = int(input("Enter your choice: "))

    if(choice == 1):
        tokenized_text = sent_tokenize(text)
        print(tokenized_text)

    elif(choice == 2):
        tokenized_word = word_tokenize(text)
        print(tokenized_word)

    elif(choice == 3):
        print(stop_words)

    elif(choice == 4):
        text2 = "How to remove the non alphabetic 4charter 1244"
        text2 = re.sub('[^a-zA-Z]', ' ', text2)
        print(text2)

    elif(choice == 5):
        e_words = ["wait", "waiting", "waited", "waits", "Learning"]
        ps = PorterStemmer()

        for w in e_words:
            print(ps.stem(w))

    elif(choice == 6):
        wordnet_lemmatizer = WordNetLemmatizer()
        text3 = "Studies Studying cries cry"

        for w in word_tokenize(text3):
            print("Lemma for '{}' is '{}'".format(
                w,
                wordnet_lemmatizer.lemmatize(w)
            ))

    elif(choice == 7):
        data = "The pink sweater fit her perfectly"
        words = word_tokenize(data)

        for word in words:
            print(nltk.pos_tag([word]))

    elif(choice == 8):

        tokens = word_tokenize(text.lower())
        filtered_words = []

        for t in tokens:
            if(t not in stop_words):
                filtered_words.append(t)

        print("Tokens:", tokens)
        print("Filtered tokens:", filtered_words)

    elif(choice == 9):
        print("Exiting...")

    else:
        print("Invalid choice")