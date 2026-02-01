from pathlib import Path
from typing import List, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field, RootModel
from langchain_openai import ChatOpenAI
from myproject.prompt_template import upsc_mcq_prompt
from myproject.loader.pdf_loader import PdfDocumentLoader
from myproject.cleaner.data_cleaner import DataCleaner
from myproject.utils.cleaner_utils import CleaningVerifier
from myproject.utils.cleandoc_accuracy_checker import AccuracyChecker
from myproject.splitter.splitter import UPSCTextSplitter, UPSC_POLITY_SEPARATORS

load_dotenv()


def main():
    # llm = ChatOpenAI(
    #     model="gpt-4o-mini",
    #     temperature=0.2,
    #     request_timeout=45,
    # )

    # 1) Load in parallel from subject/topic tree
    loader = PdfDocumentLoader(
        main_folder=Path("C:/Users/dell/Desktop/upsc_project/test_folder")
    )
    splitter = UPSCTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        min_chunk_size=50,
        separators=UPSC_POLITY_SEPARATORS,
        keep_separator=True,
    )
    documents = loader.load()

    cleaner_obj = DataCleaner(dictionary_file=Path("./myproject/utiles_file/custom_word.txt"))
    clean_doc = cleaner_obj.clean_and_filter(documents=documents, min_length=30)

    # print(f"Number of documents after cleaning: {len(clean_doc)}")
if __name__ == "__main__":
    main()
