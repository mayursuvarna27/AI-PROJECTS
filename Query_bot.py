import os
import fitz  # PyMuPDF for extracting text from PDFs
import streamlit as st
from phi.agent import Agent
from phi.model.groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Function to extract text from PDFs
def extract_text_from_pdfs(pdf_folder: str) -> dict:
    """Extract text from all PDFs in the specified folder."""
    extracted_data = {}
    if not os.path.exists(pdf_folder):
        st.error(f"Error: The folder '{pdf_folder}' does not e  xist!")
        return extracted_data
    
    for pdf_file in os.listdir(pdf_folder):
        if pdf_file.endswith(".pdf"):
            file_path = os.path.join(pdf_folder, pdf_file)
            try:
                with fitz.open(file_path) as doc:
                    text = "\n".join(page.get_text() for page in doc)
                    extracted_data[pdf_file] = text
            except Exception as e:
                st.error(f"Error reading {file_path}: {e}")
    
    return extracted_data

# Ensure correct path
pdf_folder_path = r"D:\RAG\a_new\new_data"  # Update if needed
extracted_texts = extract_text_from_pdfs(pdf_folder_path)

# Function to retrieve disease-related info
def get_disease_info(query: str = "") -> str:
    """Retrieve disease-related information from extracted PDFs."""
    if not extracted_texts:
        return "Error: No PDF data loaded. Please check the folder path."
    
    query = query.lower()
    for pdf, text in extracted_texts.items():
        if query in text.lower():
            return text[:1000]  # Return first 1000 characters of relevant content
    return "Out of context"

# Define the AI agent
agent = Agent(
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[get_disease_info],  # Only use get_disease_info
    instructions=[
        "Respond to user queries **only** based on extracted PDF content.",
        "If no relevant information is found in PDFs, respond with 'Out of context'.",
        "If the user asks specifically about anything like diagnosis of some disease or symptoms or anything as such much specifically then just respond to whatever is asked ",
        '''If the user just wants to know what a specific disease or a conditon is then repsond in the following format:
        Overview - Small introduction of the disorder 
        Identification - Defines the disorder and its key characteristics. 
        Methods used for identification - Lists diagnostic methods like biomarkers, imaging, or genetic screening. 
        Analysis - Explains disease progression, risk factors, and pathophysiology. 
        Methods & Equipment used for analysis - Covers tools like metabolomics, proteomics, and bioinformatics. 
        Treatment - Describes therapeutic options, including drugs and lifestyle interventions. 
        Surgical Treatment - Determines if surgical intervention is necessary. 
        Precision Medicine - Specifies personalized treatment strategies. 
        Role of Multiomics - Integrates genomics, transcriptomics, proteomics, and metabolomics for precision diagnosis and therapy. 
        Clinical Trials - Provides study names, summaries, and links. ''',
        '''If the user asks anything related to location or suggesting hospitals in specified city , just directly fetch the information and give the structured output with the hospital related information which should be in the below format:
        Hospital name
        Hospital location :google maps link for the particular hospital 
        Rating
        Famous doctors related to the specified condition in that particular hospital only ,**Please check the hospital website for this information to be accurate,fetch the information from there only to avoid chaos**''',
        "Also if the user asks about anything that is in the extracted pdfs do give a response ",
        "If the user asks about the authors of any article by giving the title or relevant information , give author name's as response of that specific article",
        "If the user asks specifically about a condition print only that condition dont use the above mentioned format",
        "While giving the response first print the reference article name from which the response is being fetched. And make sure that the response is being fetched from the provided pdfs only. ",
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=False,
)

# Streamlit UI
st.title("🩺 AI-Powered Medical Query System")
st.write("Ask any medical-related question based on extracted PDF content.")

user_query = st.text_input("Enter your query:", "")

if st.button("Get Response"):
    if user_query.strip():
        with st.spinner("Fetching response..."):
            response = agent.run(user_query, execute_tools=True).content # ✅ FIXED: Now using `run()`

        st.subheader("Response:")
        st.write(response if response else "No relevant data found.")  # ✅ Now prints in UI
    else:
        st.warning("Please enter a query before submitting.")
