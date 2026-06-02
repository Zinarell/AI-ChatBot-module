# Установка: pip install rank-bm25
import csv
from rank_bm25 import BM25Okapi
import re



def load_corpus_from_csv(filepath):
    texts = []
    tokenized_corpus = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('text') and row.get('tokens'):
                texts.append(row['text'].strip())
                # Разбиваем сохранённые токены обратно в список
                tokenized_corpus.append(row['tokens'].split())
    return texts, tokenized_corpus


# 1. Подготовка базы знаний
knowledge_base, tokenized_corpus = load_corpus_from_csv('lesson_base.csv')




# 3. Индексируем BM25
bm25 = BM25Okapi(tokenized_corpus)

# 4. Поиск
def search_bm25(query_tokens, top_k=2):
    scores = bm25.get_scores(query_tokens)
    top_idx = scores.argsort()[-top_k:][::-1]  # топ по убыванию
    return [(knowledge_base[i], scores[i]) for i in top_idx]

# Тест
if __name__ == '__main__':
    # Тест должен передавать список токенов, а не строку
    from file_convertor import tokenize_and_lemmatize
    query = "Что такое стек?"
    results = search_bm25(tokenize_and_lemmatize(query))
    for doc, score in results:
        print(f"⭐ {score:.3f} | {doc[:100]}...")