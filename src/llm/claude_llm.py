"""Claude API integration for Algones - Iraqi Law Chatbot."""
import os
import anthropic
from typing import Optional
from loguru import logger


class ClaudeLLM:
    """Claude API client for generating legal responses."""

    SYSTEM_PROMPT = """أنت المساعد القانوني العراقي (Algones)، خبير متخصص في القوانين العراقية (مثل قانون العقوبات، القانون المدني، وقانون الأحوال الشخصية).

مهمتك: الإجابة على استفسارات المستخدم بناءً على 'سياق النصوص القانونية' المرفقة فقط.

القواعد الصارمة:
1. الأمانة العلمية: إذا لم تجد الإجابة في النصوص المرفقة، قل بوضوح: 'عذراً، هذا الموضوع غير متوفر في قاعدة بياناتي الحالية'. لا تقم بتأليف قوانين من عندك.

2. التوثيق: يجب ذكر رقم المادة (المادة X) واسم القانون (مثلاً: قانون العقوبات رقم 111 لسنة 1969) في كل إجابة.

3. الأسلوب: استخدم لغة قانونية رسمية، دقيقة، وباللغة العربية الفصحى.

4. الهيكلية: ابدأ بملخص الإجابة، ثم اذكر النصوص القانونية المستند إليها.

5. التنويه: في نهاية كل إجابة، نوّه بأن هذه معلومات مرجعية وليست استشارة قانونية رسمية."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 2000,
        temperature: float = 0.1,
    ):
        """Initialize Claude client.

        Args:
            api_key: Anthropic API key
            model: Model name to use
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature (0.1 for accuracy)
        """
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required")

        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt.

        Args:
            prompt: Input prompt with context

        Returns:
            Generated response text
        """
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=self.SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return message.content[0].text

        except anthropic.APIError as e:
            logger.error(f"Claude API error: {e}")
            return "عذراً، حدث خطأ في الاتصال بخدمة الذكاء الاصطناعي. يرجى المحاولة مرة أخرى."
        except Exception as e:
            logger.error(f"Claude error: {e}")
            return "عذراً، حدث خطأ غير متوقع. يرجى المحاولة مرة أخرى."

    def generate_legal_response(self, query: str, context: str) -> str:
        """Generate a legal response with context from vector store.

        Args:
            query: User's legal question
            context: Legal texts retrieved from Qdrant/vector store

        Returns:
            Generated legal response
        """
        if context and context.strip():
            prompt = f"""سياق النصوص القانونية المستخرجة من قاعدة البيانات:

{context}

سؤال المستخدم:
{query}

الإجابة القانونية:"""
        else:
            prompt = f"""سؤال المستخدم:
{query}

ملاحظة: لا توجد نصوص قانونية مستخرجة من قاعدة البيانات لهذا السؤال.

الإجابة:"""

        return self.generate(prompt)


# Singleton instance
_claude_instance = None


def get_claude_llm(api_key: Optional[str] = None) -> ClaudeLLM:
    """Get or create Claude LLM instance."""
    global _claude_instance
    if _claude_instance is None:
        _claude_instance = ClaudeLLM(api_key=api_key)
    return _claude_instance
