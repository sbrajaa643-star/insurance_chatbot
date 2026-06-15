# insurance_chatbot.py
import streamlit as st
import os
import tempfile

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================
# CONFIG
# =====================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="Insurance Policy Assistant",
    page_icon="🛡️",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp{
background:
linear-gradient(
135deg,
#dbeafe,
#ffffff,
#bfdbfe
);
}

.main-title{
text-align:center;
font-size:45px;
font-weight:bold;
color:#0f172a;
}

.sub-title{
text-align:center;
font-size:18px;
color:#334155;
margin-bottom:20px;
}

.insurance-box{
background:white;
padding:15px;
border-radius:15px;
box-shadow:0px 4px 15px rgba(0,0,0,0.1);
margin-bottom:15px;
}

[data-testid="stSidebar"]{
background:#0f172a;
}

[data-testid="stSidebar"] *{
color:white;
}

.stButton button{
width:100%;
border-radius:10px;
height:45px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.markdown(
    "<div class='main-title'>🛡️ Insurance Policy Assistant</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Upload Insurance Policy PDFs and ask questions about coverage, claims, exclusions, benefits and more.</div>",
    unsafe_allow_html=True
)

if not api_key:
    st.error("GROQ_API_KEY not found in .env")
    st.stop()

# =====================================
# EMBEDDINGS
# =====================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================
# SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# =====================================
# LOAD SAVED DATABASE
# =====================================

if (
    st.session_state.vectorstore is None
    and os.path.exists("faiss_index")
):
    try:
        st.session_state.vectorstore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

        st.sidebar.success(
            "✅ Existing Insurance Database Loaded"
        )

    except:
        pass

# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.header("📂 Upload Insurance Policies")

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    st.markdown("---")

    st.markdown("""
### Supported Questions

✔ Policy Coverage

✔ Policy Benefits

✔ Exclusions

✔ Waiting Period

✔ Premium Details

✔ Claim Process

✔ Hospitalization Coverage

✔ Sum Insured

✔ Policy Comparison
""")

    if st.button("🚀 Process Policies"):

        if not uploaded_files:
            st.warning("Please upload PDFs first")
            st.stop()

        documents = []

        progress = st.progress(0)

        with st.spinner("Reading PDFs..."):

            for i, uploaded_file in enumerate(uploaded_files):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp_file:

                    tmp_file.write(
                        uploaded_file.read()
                    )

                    pdf_path = tmp_file.name

                loader = PyPDFLoader(pdf_path)

                docs = loader.load()

                documents.extend(docs)

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(
            documents
        )

        with st.spinner(
            "Creating Insurance Knowledge Base..."
        ):

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

            vectorstore.save_local(
                "faiss_index"
            )

        st.session_state.vectorstore = vectorstore

        st.success(
            f"✅ {len(uploaded_files)} Policy PDFs Processed Successfully"
        )

# =====================================
# WELCOME PANEL
# =====================================

if len(st.session_state.messages) == 0:

    st.markdown("""
<div class='insurance-box'>

### 👋 Welcome

Try Questions Like:

• What is covered under this policy?

• What are the exclusions?

• Explain claim process.

• What is the waiting period?

• Is maternity covered?

• What is the sum insured?

• Compare all uploaded policies.

</div>
""", unsafe_allow_html=True)

# =====================================
# QUICK ACTIONS
# =====================================

st.subheader("⚡ Quick Questions")

col1, col2, col3, col4 = st.columns(4)

if col1.button("Coverage"):
    st.session_state.quick_question = (
        "What is covered under this policy?"
    )

if col2.button("Exclusions"):
    st.session_state.quick_question = (
        "What are the exclusions?"
    )

if col3.button("Claim Process"):
    st.session_state.quick_question = (
        "Explain the claim process."
    )

if col4.button("Waiting Period"):
    st.session_state.quick_question = (
        "What is the waiting period?"
    )

# =====================================
# CHAT HISTORY
# =====================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =====================================
# INPUT
# =====================================

question = st.chat_input(
    "Ask insurance related questions..."
)

if "quick_question" in st.session_state:
    question = st.session_state.quick_question
    del st.session_state.quick_question

# =====================================
# CHATBOT
# =====================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if st.session_state.vectorstore is None:

            answer = """
Please upload and process insurance policy PDFs first.
"""

        else:

            retriever = (
                st.session_state.vectorstore
                .as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 8,
                        "fetch_k": 30
                    }
                )
            )

            docs = retriever.invoke(
                question
            )

            context = ""
            sources = []

            for doc in docs:

                page = doc.metadata.get(
                    "page",
                    "Unknown"
                )

                sources.append(
                    f"Page {page + 1}"
                    if isinstance(page, int)
                    else f"Page {page}"
                )

                context += f"""
[Page {page}]

{doc.page_content}

"""

            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0
            )

            prompt = f"""
You are an expert Insurance Policy Assistant.

Rules:

1. Answer ONLY from the provided context.

2. Use simple insurance language.

3. Mention:
   - Coverage
   - Benefits
   - Exclusions
   - Waiting Period
   - Claim Process
   whenever available.

4. If multiple policies exist and comparison is requested,
   compare them in a table.

5. Do not hallucinate.

6. If answer is unavailable say:

'I could not find that information in the uploaded insurance policy documents.'

Context:
{context}

Question:
{question}

Answer:
"""

            response = llm.invoke(prompt)

            answer = response.content

            if sources:

                answer += "\n\n---\n📄 **Sources:** "
                answer += ", ".join(
                    sorted(set(sources))
                )

        st.success("Answer Generated")

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

