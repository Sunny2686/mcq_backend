import os
import re
import logging
from typing import List, Dict, Optional, Set
from langchain_core.documents import Document
from spellchecker import SpellChecker




logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataCleaner:
    """
    A simple data cleaner for UPSC PDF documents.
    
    This class takes raw documents from UPSCPDFLoader and cleans them by:
    1. Removing headers and footers
    2. Removing page numbers
    3. Removing decorative/duplicate text
    4. Removing exercise/activity sections
    5. Cleaning special characters
    6. Fixing merged words
    7. Fixing fragmented words with spell checker
    8. Handling image references
    9. Cleaning quotes and citations
    
    Example:
        >>> from pdf_loader import UPSCPDFLoader
        >>> from data_cleaner import DataCleaner
        >>> 
        >>> # Load raw documents
        >>> loader = UPSCPDFLoader("./upsc_materials")
        >>> raw_docs = loader.load()
        >>> 
        >>> # Clean the documents
        >>> cleaner = DataCleaner()
        >>> cleaned_docs = cleaner.clean(raw_docs)
    """
    
    # ========================================================================
    # 🆕 FIXED: Class variable defined before __init__
    # ========================================================================
    DEFAULT_DICTIONARY_FILE = "upsc_custom_dictionary.txt"
    # ========================================================================
    
    def __init__(self, custom_headers: Optional[List[str]] = None, dictionary_file: Optional[str] = None):
        """
        Initialize the DataCleaner.
        
        Args:
            custom_headers: Optional list of additional header/footer patterns 
                          specific to your PDFs that you want to remove.
                          Example: ["My Custom Header", "Page Footer Text"]
            dictionary_file: Path to custom dictionary file
                           Default: "upsc_custom_dictionary.txt"
        """
        # Set dictionary file path
        self.dictionary_file = dictionary_file or self.DEFAULT_DICTIONARY_FILE
        
        # Initialize spell checker
        self.spell_checker = SpellChecker()
        
        # Cache for spell check results (improves performance)
        self._spell_check_cache = {}
        
        # Load custom words from file
        self.custom_words = self._load_custom_dictionary()
        print(f"Loaded {len(self.custom_words)} custom words into spell checker.")
        print(self.custom_words)
        
        # Default headers/footers commonly found in NCERT/UPSC books
        self.default_headers_footers = [
            r"Reprint \d{4}-\d{2,4}",
            r"Reprint \d{4}",
            r"©\s*NCERT",
            r"not to be republished",
            r"^Indian Constitution at Work$",
            r"^Political Theory$",
            r"^Political Science$",
            r"\bCHAPTER\s+\d+\b",           # CHAPTER 1 anywhere
            r"\bCHAPTER\s+[IVXivx]+\b",    # CHAPTER I anywhere
            r"\bChapter\s+\d+\b",           # Chapter 1 anywhere
            r"\bChapter\s+[IVXivx]+\b",
        ]
        
        if custom_headers:
            self.default_headers_footers.extend(custom_headers)
        
        self.decorative_patterns = [
            r'\b(\w+)\1\b',
            r'\b(\w+)\s+\1\b',
        ]
        
        self.merged_words_fixes = [
            ("onestate", "one state"),
            ("politicaladministrative", "political-administrative"),
            ("selfgovernment", "self-government"),
            ("selfdetermination", "self-determination"),
            ("nationstate", "nation-state"),
            ("nationstates", "nation-states"),
            ("nonagricultural", "non-agricultural"),
            ("everwidening", "ever-widening"),
            ("everascending", "ever-ascending"),
        ]
        
        self.bullet_replacements = {
            '±': '•',
            '²': '',
            '♦': '•',
            '◊': '•',
            '○': '•',
            '■': '•',
            '□': '•',
        }
            
    # =========================================================================
    # CUSTOM DICTIONARY METHODS
    # =========================================================================
    
    def _load_custom_dictionary(self) -> Set[str]:
        """
        Load custom words from dictionary file.
        
        Returns:
            Set of custom words loaded from file
        """
        custom_words = set()
        
        if not os.path.exists(self.dictionary_file):
            logger.warning(f"⚠️  Dictionary file not found: {self.dictionary_file}")
            logger.warning("Please create the file or check the path")
            return set()
        
        try:
            with open(self.dictionary_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    word = line.strip().lower()
                    
                    if not word or word.startswith('#'):
                        continue
                    
                    if word.isalpha():
                        custom_words.add(word)
                    else:
                        logger.warning(f"Line {line_num}: Invalid word '{word}' (skipped)")
            
            if custom_words:
                self.spell_checker.word_frequency.load_words(custom_words)
                logger.info(f"✓ Loaded {len(custom_words)} custom words")
            
        except Exception as e:
            logger.error(f"❌ Error loading dictionary: {e}")
        
        return custom_words
    
    def add_word(self, word: str) -> bool:
        """
        Add a new word to the custom dictionary.
        
        Args:
            word: Word to add
            
        Returns:
            True if added successfully, False otherwise
        """
        word = word.strip().lower()
        
        if not word or not word.isalpha():
            logger.warning(f"Invalid word: '{word}'")
            return False
        
        if word in self.custom_words:
            logger.info(f"Word '{word}' already exists")
            return False
        
        try:
            with open(self.dictionary_file, 'a', encoding='utf-8') as f:
                f.write(f'\n{word}')
            
            self.custom_words.add(word)
            self.spell_checker.word_frequency.load_words([word])
            
            if word in self._spell_check_cache:
                del self._spell_check_cache[word]
            
            logger.info(f"✓ Added '{word}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add word: {e}")
            return False
    
    
    def show_all_words(self) -> List[str]:
        """
        Get all custom words.
        
        Returns:
            Sorted list of custom words
        """
        return sorted(self.custom_words)
    
    def reload_dictionary(self):
        """
        Reload dictionary from file.
        
        Use this after manually editing the dictionary file.
        """
        logger.info("Reloading dictionary...")
        self._spell_check_cache.clear()
        self.custom_words = self._load_custom_dictionary()
    
    # =========================================================================
    # MAIN CLEANING METHOD
    # =========================================================================
    
    def clean(self, documents: List[Document]) -> List[Document]:
        """
        Clean a list of documents from UPSCPDFLoader.
        
        Args:
            documents: List of Document objects from UPSCPDFLoader
            
        Returns:
            List of cleaned Document objects with same metadata
        """
        logger.info(f"Starting cleaning of {len(documents)} documents")
        
        cleaned_documents = []
        
        for i, doc in enumerate(documents):
            raw_text = doc.page_content
            cleaned_text = self._apply_all_cleaning_steps(raw_text)
            
            cleaned_doc = Document(
                page_content=cleaned_text,
                metadata=doc.metadata.copy()
            )
            cleaned_doc.metadata["is_cleaned"] = True
            cleaned_documents.append(cleaned_doc)
        
        return cleaned_documents
    
    def _apply_all_cleaning_steps(self, text: str) -> str:
        """
        Apply all cleaning steps to a single text string.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Step 1: Remove headers and footers
        text = self.remove_headers_footers(text)
        # Step 2: Remove page numbers
        text = self.remove_page_numbers(text)
        
        # ====================================================================
        # 🆕 NEW: Fix OCR errors early in pipeline
        # ====================================================================
        text = self.fix_ocr_errors(text)
        # ====================================================================
        
        # Step 3: Remove decorative/duplicate text
        text = self.remove_decorative_text(text)
        
        # Step 4: Remove exercise sections
        text = self.remove_exercise_sections(text)
        
        # Step 5: Clean special characters and bullets
        text = self.clean_special_characters(text)
        
        # Step 6: Fix hyphenation
        text = self.fix_hyphenation(text)
        
        # Step 7: Fix fragmented words with spell checker
        text = self.fix_fragmented_words_with_spellcheck(text)
        
        # Step 8: Fix merged words
        text = self.fix_merged_words(text)
        
        # Step 9: Handle image references
        text = self.handle_image_references(text)
        
        # Step 10: Clean quotes and citations
        text = self.clean_quotes_citations(text)
        
        # Step 11: Normalize whitespace (always last!)
        text = self.normalize_whitespace(text)
        
        return text
    
    # =========================================================================
    # INDIVIDUAL CLEANING METHODS
    # =========================================================================
    
    def remove_headers_footers(self, text: str) -> str:
        """Remove common headers and footers from the text."""
        for pattern in self.default_headers_footers:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
        return text
    
    def remove_page_numbers(self, text: str) -> str:
        """Remove page numbers from the text."""
        text = re.sub(r'^\s*\d{1,4}\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d{1,4}\s+', '', text)
        text = re.sub(r'\s+\d{1,4}$', '', text)
        text = re.sub(r'[-|]\s*\d{1,4}\s*[-|]', '', text)
        return text
    
    # ========================================================================
    # 🆕 NEW METHOD: Fix OCR Errors
    # ========================================================================
    def fix_ocr_errors(self, text: str) -> str:
        """
        Fix common OCR errors in PDF extraction.
        
        Common OCR misreads:
        - Letter 't' or 'l' instead of number '1'
        - Letter 'O' instead of number '0'
        - Roman numerals instead of Arabic numbers
        
        Args:
            text: Input text
            
        Returns:
            Text with OCR errors fixed
        """
        ocr_fixes = {
            # Chapter number fixes
            r'\bCHAPTER\s+t\b': '',
            r'\bCHAPTER\s+l\b': '',
            r'\bCHAPTER\s+I\b': '',
            r'\bChapter\s+t\b': '',
            r'\bChapter\s+l\b': '',
            r'\bChapter\s+I\b': '',
            
            # Common character misreads
            r'\bO\b(?=\s+[a-z])': '0',  # O → 0 when followed by text
        }
        
        for pattern, replacement in ocr_fixes.items():
            text = re.sub(pattern, replacement, text)
        
        return text
    # ========================================================================
    
    def remove_decorative_text(self, text: str) -> str:
        """Remove decorative/duplicate text common in textbooks."""
        text = re.sub(r'\b(\w{4,})\1\b', r'\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(\w{4,})\s+\1\b', r'\1', text, flags=re.IGNORECASE)
        decorative_markers = [r'Chapter\s*\d+\s*Chapter\s*\d+']
        for pattern in decorative_markers:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        return text
    
    def remove_exercise_sections(self, text: str) -> str:
        """Remove exercise/activity sections from the text."""
        text = re.sub(r'\bExercises\b.*', '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"LET'S\s+DO\s+IT.*?(?=\n\n[A-Z]|\n\n\d+\.|\Z)", '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r'Check\s+your\s+progress.*?(?=\n\n[A-Z]|\n\n\d+\.\d+|\Z)', '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r'\bActivity\b.*?(?=\n\n[A-Z][a-z]|\n\n\d+\.\d+|\Z)', '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r'^\d+\.\s+(?:What|How|Why|When|Where|Which|Who|Explain|Discuss|Describe|Define|Compare|Analyse|Analyze|Examine|Evaluate|Comment|Illustrate|Justify|Assess).*?(?=\n\d+\.|\n\n|\Z)', '', text, flags=re.MULTILINE | re.DOTALL)
        return text
    
    def clean_special_characters(self, text: str) -> str:
        """Clean special characters and normalize bullet points."""
        text = self.fix_bullet_separated_text(text)
        for old_char, new_char in self.bullet_replacements.items():
            text = text.replace(old_char, new_char)
        problematic_chars = ['\x00', '\x0c', '\x0b']
        for char in problematic_chars:
            text = text.replace(char, '')
        text = re.sub(r'[—–−]', '-', text)
        text = re.sub(r'[""„]', '"', text)
        text = re.sub(r"[''‚]", "'", text)
        return text
    
    def fix_bullet_separated_text(self, text: str) -> str:
        """Fix text where bullets appear between every character."""
        bullet_char_pattern = r'•.'
        matches = re.findall(bullet_char_pattern, text)
        if len(matches) > len(text) * 0.3:
            text = text.replace('•', '')
            logger.debug("Fixed bullet-separated text")
        
        other_separators = ['·', '∙', '●', '◦']
        for sep in other_separators:
            sep_pattern = re.escape(sep) + r'.'
            sep_matches = re.findall(sep_pattern, text)
            if len(sep_matches) > len(text) * 0.3:
                text = text.replace(sep, '')
                logger.debug(f"Fixed {sep}-separated text")
        
        return text
    
    def fix_merged_words(self, text: str) -> str:
        """Fix common merged words from PDF extraction."""
        for wrong, correct in self.merged_words_fixes:
            pattern = re.compile(re.escape(wrong), re.IGNORECASE)
            text = pattern.sub(correct, text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        return text
    
    def handle_image_references(self, text: str) -> str:
        """Handle image references and placeholders in text."""
        image_patterns = [
            r'READ\s+AN\s+IMAGE',
            r'\[Image:.*?\]',
            r'\[Figure:.*?\]',
            r'\[Photo:.*?\]',
            r'See\s+(?:figure|image|photo)\s+\d+',
            r'(?:Figure|Fig\.?|Image)\s+\d+\.?\d*',
        ]
        for pattern in image_patterns:
            text = re.sub(pattern, '[IMAGE]', text, flags=re.IGNORECASE)
        return text
    
    def clean_quotes_citations(self, text: str) -> str:
        """Clean and normalize quotes and citations."""
        citation_patterns = [
            r'—\s*[\w\s,\.]+(?:Vol\.|Volume|Issue|No\.)[\w\s,\.\d]+\d{4}',
            r'Source:\s*.*?(?=\n|$)',
            r'Credit:\s*.*?(?=\n|$)',
        ]
        for pattern in citation_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s+-\s+([A-Z][a-z]+\s+[A-Z][a-z]+)', r' — \1', text)
        text = re.sub(r',\s*CAD,\s*Vol\.\s*\w+,\s*p\.\s*\d+,\s*\d+\s*\w+\s*\d{4}', '', text)
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace and newlines in text."""
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = text.strip()
        return text
    
    def fix_hyphenation(self, text: str) -> str:
        """
        Fix words broken across lines with hyphens.
        Example: 'prin-\nciples' → 'principles'
        """
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
        return text
    
    # =========================================================================
    # SPELL CHECKER METHODS
    # =========================================================================
    
    def fix_fragmented_words_with_spellcheck(self, text: str) -> str:
        """
        Fix fragmented words using spell checker validation.
        
        This method:
        1. First applies dictionary-based fixes (fast)
        2. Then uses spell checker to find and fix unknown fragments
        
        Examples:
            'sta te' → 'state'
            'con stitution' → 'constitution'
            'constitu ere' → 'constituere'
            'orga nisatio n' → 'organisation'
        
        Args:
            text: Input text
            
        Returns:
            Text with fragmented words fixed
        """
        text = self._apply_dictionary_fixes(text)
        text = self._apply_spellcheck_merging(text)
        return text
    
    def _apply_dictionary_fixes(self, text: str) -> str:
        """
        Apply known fragmentation fixes.
        
        This is faster than spell checking and handles common cases.
        """
        # ====================================================================
        # 🆕 ENHANCED: Added more fragmentation patterns
        # ====================================================================
        fragments = {
            # Short common words
            r'\bsta ?te\b': 'state',
            r'\bsta ?tes\b': 'states',
            r'\bna ?tion\b': 'nation',
            r'\bna ?tions\b': 'nations',
            r'\bna ?tional\b': 'national',
            r'\bpeo ?ple\b': 'people',
            r'\bgo ?vern\b': 'govern',
            r'\bgo ?vernment\b': 'government',
            r'\bpo ?wer\b': 'power',
            r'\bri ?ght\b': 'right',
            r'\bri ?ghts\b': 'rights',
            
            # Latin/technical terms
            r'\bcon ?stitu ?ere\b': 'constituere',
            r'\bcon ?stitu ?ti?on\b': 'constitution',
            r'\bcon ?stitu ?tional\b': 'constitutional',
            
            # Common function words
            r'\ba ?nd\b': 'and',
            r'\bmean ?s\b': 'means',
            r'\bthe ?re\b': 'there',
            r'\bwhe ?re\b': 'where',
            r'\bwhe ?ther\b': 'whether',
            
            # Political terms
            r'\bde ?mocracy\b': 'democracy',
            r'\bde ?mocratic\b': 'democratic',
            r'\ble ?gislature\b': 'legislature',
            r'\ble ?gislative\b': 'legislative',
            r'\bju ?diciary\b': 'judiciary',
            r'\bju ?dicial\b': 'judicial',
            r'\bfe ?deral\b': 'federal',
            r'\bfe ?deralism\b': 'federalism',
            
            # 🆕 NEW: Additional patterns for your specific case
            r'\borga ?ni[sz]atio ?n\b': 'organisation',
            r'\borga ?ni[sz]e\b': 'organise',
            r'\bva ?riously\b': 'variously',
            r'\bva ?rious\b': 'various',
            r'\bprinci ?ples?\b': 'principles',
            r'\bprinci ?pal\b': 'principal',
            
            # 🆕 Handle merged + fragmented: "ofprincip Ies" → "of principles"
            r'\bof\s*princi ?p\s*[lI]es\b': 'of principles',
            r'\bof\s*princi ?ple\b': 'of principle',
        }
        # ====================================================================
        
        for pattern, replacement in fragments.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # Generic patterns for very short fragments
        text = re.sub(r'\b([a-z]) ([a-z]{1,2})\b', r'\1\2', text, flags=re.IGNORECASE)
        
        return text
    
    def _apply_spellcheck_merging(self, text: str) -> str:
        """
        Use spell checker to merge word fragments.
        
        🆕 ENHANCED: Now handles up to 3-word fragments
        """
        words = text.split()
        fixed = []
        i = 0
        
        while i < len(words):
            current_word = words[i]
            
            # Check if current word is misspelled
            if not self._is_valid_word(current_word) and i < len(words) - 1:
                next_word = words[i + 1]
                
                # ============================================================
                # Try merging with next 1 word
                # ============================================================
                merged = current_word + next_word
                
                if self._is_valid_word(merged):
                    fixed.append(merged)
                    logger.debug(f"Merged: '{current_word} {next_word}' → '{merged}'")
                    i += 2
                    continue
                
                # ============================================================
                # 🆕 NEW: Try merging with next 2 words (for "orga nisatio n")
                # ============================================================
                if i < len(words) - 2:
                    third_word = words[i + 2]
                    merged_three = current_word + next_word + third_word
                    
                    if self._is_valid_word(merged_three):
                        fixed.append(merged_three)
                        logger.debug(f"Merged: '{current_word} {next_word} {third_word}' → '{merged_three}'")
                        i += 3
                        continue
                # ============================================================
            
            # Keep word as is
            fixed.append(current_word)
            i += 1
        
        return ' '.join(fixed)
    
    def _is_valid_word(self, word: str) -> bool:
        """
        Check if a word is spelled correctly.
        
        Uses spell checker with caching for performance.
        
        Args:
            word: Word to validate
            
        Returns:
            True if word is valid, False if misspelled
        """
        # Check cache first
        if word in self._spell_check_cache:
            return self._spell_check_cache[word]
        
        # Short words are usually OK (a, an, is, etc.)
        if len(word) <= 2:
            self._spell_check_cache[word] = True
            return True
        
        # ALL CAPS words are usually OK (USA, PDF, etc.)
        if word.isupper():
            self._spell_check_cache[word] = True
            return True
        
        # Words with numbers are usually OK
        if any(c.isdigit() for c in word):
            self._spell_check_cache[word] = True
            return True
        
        # Check with spell checker
        word_lower = word.lower()
        is_valid = word_lower in self.spell_checker
        
        # Cache result
        self._spell_check_cache[word] = is_valid
        
        return is_valid
    
    # =========================================================================
    # FILTER METHODS
    # =========================================================================
    
    def filter_empty_documents(
        self, 
        documents: List[Document], 
        min_length: int = 50
    ) -> List[Document]:
        """Remove empty and too-short documents after cleaning."""
        original_count = len(documents)
        filtered_docs = [
            doc for doc in documents
            if len(doc.page_content.strip()) >= min_length 
        ]
        
        removed_count = original_count - len(filtered_docs)
        
        if removed_count > 0:
            logger.info(f"Filtered out {removed_count} empty/short documents "
                       f"(kept {len(filtered_docs)} of {original_count})")
        
        return filtered_docs
    
    def clean_and_filter(
        self, 
        documents: List[Document], 
        min_length: int = 50
    ) -> List[Document]:
        """Clean documents AND filter out empty/short ones in one step."""
        cleaned_docs = self.clean(documents)
        filtered_docs = self.filter_empty_documents(cleaned_docs, min_length)
        return filtered_docs