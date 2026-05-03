# ── IMPORTS ──────────────────────────────────────────────
# streamlit = library that turns Python code into a webpage
import streamlit as st

# os = lets Python read system environment variables (.env file)
import os

# load_dotenv = reads .env file, loads GROQ_API_KEY into memory
from dotenv import load_dotenv

# PyPDFLoader = reads PDF and converts pages into text
from langchain_community.document_loaders import PyPDFLoader

# RecursiveCharacterTextSplitter = cuts long text into small chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
# HuggingFaceEmbeddings = converts text chunks into vectors (numbers)
from langchain_community.embeddings import HuggingFaceEmbeddings

# FAISS = vector database, stores vectors, searches similar ones fast
from langchain_community.vectorstores import FAISS

# ChatGroq = connects to Groq API to use Llama3.1 as our LLM
from langchain_groq import ChatGroq

# these 3 = build RAG chain with memory (same as v2)
# modern LangChain 2025 = chains moved to langchain package directly
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# HumanMessage/AIMessage = message types stored in chat history
from langchain_core.messages import HumanMessage, AIMessage

# tempfile = creates temporary folder to save uploaded PDF on disk
import tempfile
# ── LOAD SECRET KEY ──────────────────────────────────────
# load_dotenv() reads .env file and loads GROQ_API_KEY into memory
load_dotenv()

# ── PAGE SETUP ───────────────────────────────────────────
# st.set_page_config = sets webpage title and icon in browser tab
st.set_page_config(
    page_title="RAG Chatbot",  # title shown in browser tab
    page_icon="🤖"             # emoji icon shown in browser tab
)

# st.title = big heading shown on webpage
st.title("🤖 Chat with your PDF")

# st.write = smaller text shown on webpage
# ── SESSION STATE SETUP ──────────────────────────────────
# st.session_state = sticky notes for our app
# without this, app forgets everything on every interaction
# we check "if not in session_state" = only runs ONCE, not every time

if "chat_history" not in st.session_state:
    # chat_history = list that stores all past messages
    # starts empty = no messages yet
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    # vectorstore = our FAISS database
    # starts as None = no PDF uploaded yet
    st.session_state.vectorstore = None

if "chain" not in st.session_state:
    # chain = our RAG pipeline (PDF→chunks→FAISS→LLM)
    # starts as None = not built yet
    st.session_state.chain = None
    # ── SIDEBAR — API KEY INPUT ───────────────────────────────
# st.sidebar = left panel on webpage (like settings drawer)
with st.sidebar:

    # st.header = medium sized heading inside sidebar
    st.header("⚙️ Settings")

    # st.text_input = text box where user types
    # type="password" = hides text (shows *** like password)
    groq_api_key = st.text_input(
        "Enter Groq API Key",  # label shown above input box
        type="password"        # hides key from screen
    )

    # st.file_uploader = upload button on webpage
    # type=["pdf"] = only allows PDF files, blocks other types
    uploaded_file = st.file_uploader(
        "Upload your PDF",  # label shown above button
        type=["pdf"]        # only PDF allowed
    )
    # ── PDF PROCESSING FUNCTION ───────────────────────────────
# def = defines a function (reusable block of code)
# process_pdf = our function name
# uploaded_file = PDF file passed into this function

def process_pdf(uploaded_file, groq_api_key):

    # tempfile.NamedTemporaryFile = creates temporary file on disk
    # delete=False = don't delete file immediately after creating
    # suffix=".pdf" = give it .pdf extension so LangChain reads it correctly
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:

        # tmp_file.write = save uploaded PDF bytes into temp file
        # uploaded_file.read() = reads raw bytes of uploaded PDF
        tmp_file.write(uploaded_file.read())

        # tmp_file.name = path to temp file on disk
        # example: "C:/Users/muham/AppData/Local/Temp/tmpXYZ.pdf"
        tmp_path = tmp_file.name

    # PyPDFLoader = reads PDF from disk path, converts to text
    loader = PyPDFLoader(tmp_path)

    # loader.load() = returns list of pages as Document objects
    documents = loader.load()

    # RecursiveCharacterTextSplitter = cuts long text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,    # each chunk = max 500 characters
        chunk_overlap=50   # 50 characters overlap between chunks
                           # overlap = prevents cutting sentences mid-way
    )

    # splitter.split_documents = splits all pages into chunks
    chunks = splitter.split_documents(documents)

    # HuggingFaceEmbeddings = converts chunks into vectors
    # all-MiniLM-L6-v2 = same model we used in v1 and v2
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # FAISS.from_documents = creates vector database from chunks
    # stores all 384-dim vectors in memory for fast search
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # ChatGroq = connects to Groq API
    # model = llama-3.1-8b-instant (fast, free)
    # temperature=0 = no creativity, only factual answers from PDF
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        groq_api_key=groq_api_key  # key from sidebar input
    )

    # return both vectorstore and llm
    # we need both to build the chain next
    return vectorstore, llm
# ── BUILD RAG CHAIN FUNCTION ──────────────────────────────
# this function builds the full RAG pipeline with memory
# same logic as v2 — just wrapped in a function now

def build_chain(vectorstore, llm):

    # vectorstore.as_retriever() = converts FAISS into retriever
    # retriever = tool that searches FAISS for relevant chunks
    retriever = vectorstore.as_retriever()

    # PROMPT 1 = reformulate question using chat history
    # same as v2 — makes question standalone using past context
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given chat history and latest question, "
                   "reformulate a standalone question. "
                   "Return question as-is if already standalone."),
        MessagesPlaceholder("chat_history"),  # slot for past messages
        ("human", "{input}"),                 # current user question
    ])

    # create_history_aware_retriever = retriever that uses chat history
    # combines PROMPT 1 + retriever into one smart retriever
    history_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # PROMPT 2 = answer question using retrieved chunks
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using context below. "
                   "If answer not in context, say you don't know.\n\n"
                   "{context}"),              # slot for retrieved chunks
        MessagesPlaceholder("chat_history"),  # slot for past messages
        ("human", "{input}"),                 # current user question
    ])

    # create_stuff_documents_chain = stuffs chunks into prompt
    # "stuff" = put all chunks directly into prompt context
    doc_chain = create_stuff_documents_chain(llm, qa_prompt)

    # create_retrieval_chain = combines retriever + doc_chain
    # full pipeline: question → retrieve chunks → answer
    chain = create_retrieval_chain(history_retriever, doc_chain)

    return chain  # return complete RAG chain
# ── MAIN APP LOGIC ────────────────────────────────────────
# this runs when user uploads PDF and enters API key

if uploaded_file and groq_api_key:
    # check if PDF already processed = don't reprocess same PDF
    if st.session_state.vectorstore is None:

        # st.spinner = shows loading message while processing
        with st.spinner("📄 Processing PDF... please wait"):

            # call process_pdf function we built above
            vectorstore, llm = process_pdf(uploaded_file, groq_api_key)

            # save to session_state = sticky notes
            st.session_state.vectorstore = vectorstore

            # build RAG chain and save to session_state
            st.session_state.chain = build_chain(vectorstore, llm)

        # st.success = green success message on webpage
        st.success("✅ PDF processed! Ask your questions below.")

# ── DISPLAY CHAT HISTORY ──────────────────────────────────
# loop through all past messages and show on screen
for message in st.session_state.chat_history:

    # isinstance = checks what type of object message is
    if isinstance(message, HumanMessage):

        # st.chat_message("user") = shows message on RIGHT side
        with st.chat_message("user"):
            st.write(message.content)  # show user message text

    else:
        # st.chat_message("assistant") = shows message on LEFT side
        with st.chat_message("assistant"):
            st.write(message.content)  # show bot answer text

# ── CHAT INPUT ────────────────────────────────────────────
# st.chat_input = text box at bottom of page like WhatsApp
user_question = st.chat_input("Ask a question about your PDF...")

if user_question and st.session_state.chain:

    # show user question immediately on screen
    with st.chat_message("user"):
        st.write(user_question)

    # st.spinner = loading while LLM generates answer
    with st.spinner("🤔 Thinking..."):

        # chain.invoke = runs full RAG pipeline
        # passes question + chat history
        response = st.session_state.chain.invoke({
            "input": user_question,
            "chat_history": st.session_state.chat_history
        })

    # show answer on screen
    with st.chat_message("assistant"):
        st.write(response["answer"])

    # save both question and answer to chat history
    st.session_state.chat_history.append(HumanMessage(content=user_question))
    st.session_state.chat_history.append(AIMessage(content=response["answer"]))

elif user_question and not st.session_state.chain:
    # if user types but no PDF uploaded yet
    st.warning("⚠️ Please upload a PDF and enter Groq API key first!")