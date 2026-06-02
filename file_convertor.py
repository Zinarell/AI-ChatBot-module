import csv
import re
import pdfplumber
import pymorphy3

INPUT_PDF = 'lesson.pdf'
OUTPUT_CSV = 'lesson_base.csv'

morph = pymorphy3.MorphAnalyzer()
STOPWORDS = {"и", "в", "на", "с", "по", "а", "но", "или", "что", "как", "это", "не", "же", "бы", "ли", "тот", "так", "о"}

def tokenize(text):
    words = re.findall(r'[а-яёa-z0-9]+', text.lower())
    return [
        morph.parse(w)[0].normal_form
        for w in words
        if w not in STOPWORDS and len(w) > 2
    ]


def chunk_text(text, max_words=130, overlap=25):
    """Надёжная нарезка: сначала по абзацам, потом по длине с перекрытием"""
    # Чистим одиночные переносы, сохраняем двойные
    cleaned = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    paragraphs = [p.strip() for p in cleaned.split('\n\n') if len(p.strip()) > 10]
    
    chunks = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            chunks.append(para)
            continue
            
        # Длинный абзац режем по словам с overlap
        for i in range(0, len(words), max_words):
            chunk_words = words[i:i+max_words]
            chunks.append(" ".join(chunk_words))
            # Готовим overlap для следующего куска
            if len(chunk_words) > overlap:
                words[i+max_words:i+max_words] = chunk_words[-overlap:]
                
    return chunks

def tokenize_and_lemmatize(text: str) -> list[str]:
    raw = re.findall(r'[а-яёa-z0-9]+', text.lower())
    return [morph.parse(t)[0].normal_form for t in raw if t not in STOPWORDS]

def main():
    print(f"📖 Читаю {INPUT_PDF}...")
    full_text = ""
    with pdfplumber.open(INPUT_PDF) as pdf:
        for page in pdf.pages:
            full_text += page.extract_text() + "\n\n"

    print("✂️ Нарезаю на чанки...")
    raw_chunks = chunk_text(full_text)
    
    dataset = []
    for chunk in raw_chunks:
        tokens = tokenize(chunk)
        if tokens:
            dataset.append([chunk, " ".join(tokens)])

    print(f"💾 Сохраняю {len(dataset)} чанков в {OUTPUT_CSV}...")
    with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'tokens'])
        writer.writerows(dataset)

    print("✅ Готово!")
        

if __name__ == '__main__':
    main()