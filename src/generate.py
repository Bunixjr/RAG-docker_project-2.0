import os
# Отключаем проверку обновлений в интернете
os.environ["HF_HUB_OFFLINE"] = "1" 

import ollama
import chromadb
from sentence_transformers import SentenceTransformer
import json
import re
from ingest import MAPPING  # Импортируем словарь с названиями произведений

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "chekhov_texts"
MODEL_NAME = "intfloat/multilingual-e5-small"
LLM_MODEL = "qwen2.5:7b"

def find_context(query: str):
    """Ищет текст в базе (векторный поиск + точный поиск по JSON)"""
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    # 1. Векторный поиск (берем 2 куска для полного контекста)
    query_embedding = model.encode([f"query: {query}"]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=2)
    
    context_texts = []
    best_source_text = "" 
    best_work = ""

    for i in range(len(results['documents'][0])):
        text = results['documents'][0][i]
        meta = results['metadatas'][0][i]
        short_text = text[:1500] 
        context_texts.append(f"Произведение: {meta['work']}\nТекст:\n{short_text}")
        if not best_source_text:
            best_source_text = text
            best_work = meta['work']

    # 2. Точный поиск по JSON (Гибрид)
    names = re.findall(r'\b[А-ЯЁ][а-яё]+\b', query) # /b границы слова
    stop_words = ["кто", "как", "какое", "в", "сколько", "такая", "такие", "какие", "где", "когда", "почему"]
    target_names = [n for n in names if n.lower() not in stop_words]
    
    # Проверяем, упоминается ли в вопросе конкретное произведение
    works_in_query = []
    for work_key, (work_title, author) in MAPPING.items():
        if work_title.lower() in query.lower():
            works_in_query.append(work_title)
    
    if target_names:
        try:
            with open(f"{CHROMA_DB_PATH}/chunks.json", "r", encoding="utf-8") as f:
                all_chunks = json.load(f)
            for chunk in all_chunks:
                # Если в вопросе есть название произведения — ищем только в нём
                if works_in_query and chunk['work'] not in works_in_query:
                    continue
                
                if any(name in chunk['text'] for name in target_names):
                    exact_text = f"!!! ВАЖНЫЙ ФРАГМЕНТ !!!\nПроизведение: {chunk['work']}\nТекст:\n{chunk['text'][:1500]}"
                    context_texts.insert(0, exact_text)
                    
                    sentences = re.split(r'(?<=[.!?])\s+', chunk['text']) # режем там, где точка/!/? и пробел
                    for s in sentences:
                        if any(name in s for name in target_names):
                            clean_sentence = " ".join(s.split())
                            best_source_text = clean_sentence
                            best_work = chunk['work']
                            break
                    break
        except FileNotFoundError:
            print("  ⚠️ Файл chunks.json не найден.")

    return "\n\n---\n\n".join(context_texts), best_source_text, best_work

def ask_llm(query: str):
    # Защита от спецсимволов и Backspace
    query = re.sub(r'[^а-яА-Яa-zA-Z0-9\s]', '', query)
    query = " ".join(query.split())
    
    print(f"\n🔎 Вопрос: '{query}'")

    # РАСШИРЕННЫЙ УМНЫЙ ФИЛЬТР (Стоп-слова)
    bad_topics = [
        "погода", "политика", "футбол", "спорт", "новости", "курс", "доллар", "евро", 
        "программирование", "код", "питон", "математика", "уравнение", "месяц", "год", "календарь",
        "борщ", "яйцо", "сварить", "приготовить", "выборы", "президент", "2027", "время", 
        "час", "день", "сутки", "калькулятор", "+", "=", "сколько будет"
    ]
    
    if any(topic in query.lower() for topic in bad_topics):
        print("\n💬 ОТВЕТ НЕЙРОСЕТИ:")
        print("-" * 50)
        print("Извините, я — литературный помощник. Я не умею решать математические задачи, искать информацию не по теме или готовить еду. Спросите меня о произведениях А. П. Чехова!")
        print("-" * 50)
        return 

    print("  [1/4] Загрузка модели для поиска (e5) и базы ChromaDB...")
    context, source_text, source_work = find_context(query) 
    print(f"  [2/4] Контекст найден! (Размер: {len(context)} символов).")
    
    prompt = f"""Ты — литературный помощник. Твоя задача — ответить на вопрос, опираясь на текст.

Вот текст:
{context}

Вопрос пользователя: {query}

ВАЖНОЕ ПРАВИЛО:
Если вопрос состоит из двух частей (например, "Кто это? Сколько лет?"), и ты знаешь ответ только на одну часть, ответь на ту часть, которую знаешь. Не отказывайся от ответа полностью из-за того, что второй части нет в тексте!

Если в тексте есть имя персонажа, но нет его возраста, напиши: "Имя — [описание из текста]. Информации о возрасте нет."
Если в тексте есть описание места (например, "имение Сорина"), напиши его.

Твой ответ:"""

    print("  [3/4] Отправка запроса в Ollama (модель qwen2.5:7b)...")
    print("        ⏳ Пожалуйста, подождите. Генерация ответа...")
    
    try:
        response = ollama.chat(
            model=LLM_MODEL, 
            messages=[{'role': 'user', 'content': prompt}],
            options={'keep_alive': '5m'}
        )
        print("  [4/4] Ответ получен!\n")
        
        answer_text = response['message']['content']
        print("💬 ОТВЕТ НЕЙРОСЕТИ:")
        print("-" * 50)
        print(answer_text)
        print("-" * 50)
        
        # УМНЫЙ ВЫВОД ЦИТАТЫ
        answer_lower = answer_text.lower()
        is_no_answer = any(phrase in answer_lower for phrase in [
            "нет ответа", "не знаю", "не сказано", "нет информации", "не могу ответить", "не содержится информации"
        ])
        
        if not is_no_answer and source_text and len(answer_text.strip()) > 10:
            print("\n📚 ИСТОЧНИК И ЦИТАТА-ДОКАЗАТЕЛЬСТВО:")
            print(f"Произведение: {source_work}")
            print(f"Цитата: «{source_text.strip()}»") 
            print("-" * 50)

    except Exception as e:
        print(f"\n❌ ОШИБКА при работе с Ollama: {e}")

if __name__ == "__main__":
    print("=" * 50)
    print("📚 Литературный RAG-помощник по текстам А. П. Чехова")
    print("=" * 50)
    print("Введите 'выход' или 'exit', чтобы завершить работу.\n")
    
    while True:
        user_query = input("👉 Ваш вопрос: ")
        
        if user_query.lower() in ['выход', 'exit', 'quit']:
            print("До свидания!")
            break
            
        if not user_query.strip():
            continue
            
        ask_llm(user_query)
        print("\n" + "-" * 50 + "\n")