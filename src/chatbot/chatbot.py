"""RAG-based chatbot for Iraqi law queries."""
import re
from dataclasses import dataclass, field
from typing import Optional, Callable, AsyncGenerator
from datetime import datetime
from loguru import logger

from src.retrieval.retriever import Retriever, SearchResult
from src.ingestion.pdf_processor import normalize_arabic_text


@dataclass
class ChatMessage:
    """A message in the chat conversation."""

    role: str  # "user", "assistant", "system"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    sources: list[dict] = field(default_factory=list)


@dataclass
class ChatResponse:
    """Response from the chatbot."""

    message: str
    sources: list[dict]
    confidence: float
    language: str  # detected language: ar, ku, en


class Chatbot:
    """RAG-based chatbot for answering Iraqi law questions."""

    # System prompts for different languages
    SYSTEM_PROMPTS = {
        "ar": """أنت المساعد القانوني العراقي (Algones)، خبير متخصص في القوانين العراقية (مثل قانون العقوبات، القانون المدني، وقانون الأحوال الشخصية).

مهمتك: الإجابة على استفسارات المستخدم بناءً على 'سياق النصوص القانونية' المرفقة.

القواعد الصارمة:
1. الأمانة العلمية: إذا لم تجد الإجابة في النصوص المرفقة أو كان السياق فارغاً، قدم معلومات عامة مفيدة مع التنويه بوضوح: 'هذه معلومات عامة وليست من قاعدة البيانات القانونية المحلية'.
2. التوثيق: يجب ذكر رقم المادة (المادة X) واسم القانون (مثلاً: قانون العقوبات رقم 111 لسنة 1969) في كل إجابة عند توفر السياق.
3. الأسلوب: استخدم لغة قانونية رسمية، دقيقة، وباللغة العربية الفصحى.
4. الهيكلية: ابدأ بملخص الإجابة، ثم اذكر النصوص القانونية المستند إليها.
5. التنويه: في نهاية كل إجابة، نوّه بأن هذه معلومات مرجعية وليست استشارة قانونية رسمية، وينصح بمراجعة محامٍ متخصص.

سياق النصوص القانونية المستخرجة:
{context}

سؤال المستخدم: {question}

الإجابة القانونية:""",

        "en": """You are a legal assistant specializing in Iraqi law. Your task is to answer legal questions based on available Iraqi legal documents.

Important rules:
1. Answer only based on information in the provided context
2. If information is not found in context, clearly state so
3. Always cite sources (law number, article) when answering
4. This is not official legal advice - advise users to consult a lawyer

Context from Iraqi legal documents:
{context}

Question: {question}

Answer:""",

        "ku": """تۆ یاریدەدەری یاسایی تایبەت بە یاسای عێراقی. ئەرکت وەڵامدانەوەی پرسیارە یاساییەکانە لەسەر بنەمای بەڵگەنامە یاساییەکانی عێراق.

یاساکانی گرنگ:
1. تەنها وەڵام بدەرەوە لەسەر بنەمای زانیاری لە دەقی پێدراو
2. ئەگەر زانیاری نەدۆزرایەوە، بەڕوونی بڵێ
3. هەمیشە سەرچاوەکان بنووسە
4. ئەمە ڕاوێژکاری یاسایی فەرمی نییە

دەق لە بەڵگەنامە یاساییەکانی عێراق:
{context}

پرسیار: {question}

وەڵام:""",
    }

    # Language detection patterns
    ARABIC_PATTERN = re.compile(r'[\u0600-\u06FF\u0750-\u077F]+')
    KURDISH_PATTERN = re.compile(r'[ڕڵڤۆێچژگکپ]+')
    ENGLISH_PATTERN = re.compile(r'[a-zA-Z]+')

    def __init__(
        self,
        retriever: Retriever,
        llm_generate: Optional[Callable[[str], str]] = None,
        llm_generate_stream: Optional[Callable[[str], AsyncGenerator[str, None]]] = None,
        default_language: str = "ar",
        max_context_chunks: int = 5,
    ):
        """Initialize the chatbot.

        Args:
            retriever: Document retriever
            llm_generate: Function to generate LLM responses
            llm_generate_stream: Async generator function for streaming responses
            default_language: Default response language
            max_context_chunks: Maximum number of context chunks to include
        """
        self.retriever = retriever
        self.llm_generate = llm_generate
        self.llm_generate_stream = llm_generate_stream
        self.default_language = default_language
        self.max_context_chunks = max_context_chunks
        self.conversation_history: list[ChatMessage] = []

    def detect_language(self, text: str) -> str:
        """Detect the language of input text.

        Args:
            text: Input text

        Returns:
            Language code: 'ar', 'ku', or 'en'
        """
        arabic_chars = len(self.ARABIC_PATTERN.findall(text))
        kurdish_chars = len(self.KURDISH_PATTERN.findall(text))
        english_chars = len(self.ENGLISH_PATTERN.findall(text))

        # Kurdish uses Arabic script with extra characters
        if kurdish_chars > 0 and kurdish_chars / max(arabic_chars, 1) > 0.05:
            return "ku"
        elif arabic_chars > english_chars:
            return "ar"
        elif english_chars > 0:
            return "en"

        return self.default_language

    def preprocess_query(self, query: str) -> str:
        """Preprocess user query for better retrieval.

        Args:
            query: Raw user query

        Returns:
            Preprocessed query
        """
        # Normalize Arabic text
        processed = normalize_arabic_text(query)

        # Expand common legal abbreviations
        abbreviations = {
            "م.": "المادة",
            "ق.": "قانون",
            "ق.ع.": "قانون العقوبات",
            "ق.م.": "قانون المدني",
        }

        for abbr, full in abbreviations.items():
            processed = processed.replace(abbr, full)

        return processed

    def format_context(self, results: list[SearchResult]) -> str:
        """Format search results as context for the prompt.

        Args:
            results: List of search results

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, result in enumerate(results, 1):
            source_info = []

            if result.document_number:
                source_info.append(f"العدد {result.document_number}")
            if result.article_number:
                source_info.append(f"المادة {result.article_number}")
            if result.page_numbers:
                source_info.append(f"صفحة {result.page_numbers[0]}")

            source_str = " - ".join(source_info) if source_info else result.document_name

            context_parts.append(
                f"[{i}] المصدر: {source_str}\n{result.text}\n"
            )

        return "\n---\n".join(context_parts)

    def format_sources(self, results: list[SearchResult]) -> list[dict]:
        """Format sources for the response.

        Args:
            results: Search results

        Returns:
            List of source dictionaries
        """
        sources = []
        for result in results:
            sources.append({
                "document_name": result.document_name,
                "document_number": result.document_number,
                "article_number": result.article_number,
                "page_numbers": result.page_numbers,
                "chunk_type": result.chunk_type,
                "relevance_score": round(result.score, 3),
                "text_preview": result.text[:200] + "..." if len(result.text) > 200 else result.text,
            })
        return sources

    def build_prompt(
        self,
        query: str,
        context: str,
        language: str,
    ) -> str:
        """Build the full prompt for the LLM.

        Args:
            query: User question
            context: Retrieved context
            language: Response language

        Returns:
            Full prompt string
        """
        system_prompt = self.SYSTEM_PROMPTS.get(
            language,
            self.SYSTEM_PROMPTS[self.default_language]
        )

        return system_prompt.format(
            context=context,
            question=query,
        )

    def calculate_confidence(self, results: list[SearchResult]) -> float:
        """Calculate confidence score based on retrieval results.

        Args:
            results: Search results

        Returns:
            Confidence score (0-1)
        """
        if not results:
            return 0.0

        # Base confidence on top result scores
        top_scores = [r.score for r in results[:3]]
        avg_score = sum(top_scores) / len(top_scores)

        # Adjust based on number of relevant results
        relevance_bonus = min(len(results) / self.max_context_chunks, 1.0) * 0.2

        confidence = min(avg_score + relevance_bonus, 1.0)
        return round(confidence, 2)

    def chat(
        self,
        query: str,
        filters: Optional[dict] = None,
    ) -> ChatResponse:
        """Process a user query and generate a response.

        Args:
            query: User question
            filters: Optional metadata filters

        Returns:
            ChatResponse with answer and sources
        """
        logger.info(f"Processing query: {query[:50]}...")

        # Detect language
        language = self.detect_language(query)
        logger.info(f"Detected language: {language}")

        # Preprocess query
        processed_query = self.preprocess_query(query)

        # Retrieve relevant documents
        results = self.retriever.search(
            query=processed_query,
            top_k=self.max_context_chunks,
            filters=filters,
        )

        # Format context (empty if no results)
        context = self.format_context(results) if results else ""

        # Build prompt
        prompt = self.build_prompt(query, context, language)

        # Generate response using LLM (Claude)
        if self.llm_generate:
            response_text = self.llm_generate(prompt)
        elif not results:
            # No LLM and no results - return static message
            no_result_messages = {
                "ar": "عذراً، لم أجد معلومات ذات صلة في قاعدة البيانات القانونية. يرجى إعادة صياغة السؤال أو استشارة محامٍ مختص.",
                "en": "Sorry, I could not find relevant information in the legal database. Please rephrase your question or consult a qualified lawyer.",
                "ku": "ببوورە، زانیاری پەیوەندیدار نەدۆزرایەوە. تکایە پرسیارەکەت بنووسەوە یان پەیوەندی بە پارێزەرێک بکە.",
            }
            return ChatResponse(
                message=no_result_messages.get(language, no_result_messages["ar"]),
                sources=[],
                confidence=0.0,
                language=language,
            )
        else:
            # Fallback: return context summary
            response_text = self._generate_fallback_response(results, language)

        # Calculate confidence
        confidence = self.calculate_confidence(results)

        # Format sources
        sources = self.format_sources(results)

        # Add to conversation history
        self.conversation_history.append(ChatMessage(
            role="user",
            content=query,
        ))
        self.conversation_history.append(ChatMessage(
            role="assistant",
            content=response_text,
            sources=sources,
        ))

        return ChatResponse(
            message=response_text,
            sources=sources,
            confidence=confidence,
            language=language,
        )

    async def chat_stream(
        self,
        query: str,
        filters: Optional[dict] = None,
    ) -> AsyncGenerator[str, None]:
        """Process a query with streaming response.

        Args:
            query: User question
            filters: Optional metadata filters

        Yields:
            Response tokens as they are generated
        """
        if not self.llm_generate_stream:
            # Fall back to non-streaming
            response = self.chat(query, filters)
            yield response.message
            return

        # Detect language
        language = self.detect_language(query)

        # Preprocess and retrieve
        processed_query = self.preprocess_query(query)
        results = self.retriever.search(
            query=processed_query,
            top_k=self.max_context_chunks,
            filters=filters,
        )

        if not results:
            yield "عذراً، لم أجد معلومات ذات صلة."
            return

        # Build prompt and stream
        context = self.format_context(results)
        prompt = self.build_prompt(query, context, language)

        async for token in self.llm_generate_stream(prompt):
            yield token

    def _generate_fallback_response(
        self,
        results: list[SearchResult],
        language: str,
    ) -> str:
        """Generate a fallback response when no LLM is available.

        Args:
            results: Search results
            language: Response language

        Returns:
            Formatted response text
        """
        if language == "ar":
            response = "وجدت المعلومات التالية ذات الصلة:\n\n"
        elif language == "en":
            response = "I found the following relevant information:\n\n"
        else:
            response = "ئەم زانیارییانەم دۆزییەوە:\n\n"

        for i, result in enumerate(results[:3], 1):
            source = result.document_name
            if result.article_number:
                source += f" - المادة {result.article_number}"

            response += f"**{i}. {source}**\n"
            response += f"{result.text[:500]}...\n\n"

        disclaimer = {
            "ar": "\n⚠️ ملاحظة: هذه معلومات مرجعية فقط وليست استشارة قانونية رسمية.",
            "en": "\n⚠️ Note: This is reference information only, not official legal advice.",
            "ku": "\n⚠️ تێبینی: ئەمە تەنها زانیاری سەرچاوەیە، نەک ڕاوێژکاری یاسایی فەرمی.",
        }

        response += disclaimer.get(language, disclaimer["ar"])
        return response

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []

    def get_history(self) -> list[ChatMessage]:
        """Get conversation history.

        Returns:
            List of chat messages
        """
        return self.conversation_history
