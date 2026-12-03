import os
import re
import random
import tempfile

import nltk
import pandas as pd
import pymorphy2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from gtts import gTTS
import pygame
import speech_recognition as sr
from natasha import Segmenter, NewsEmbedding, NewsNERTagger

# Инициализация
nltk.download('punkt', quiet=True)
pygame.mixer.init()

# Настройки
HIST_THEME_LEN = 10
STATS = {'intent': 0, 'dialog': 0, 'failure': 0, 'instrument_info': 0,
         'sentiment_positive': 0, 'sentiment_negative': 0, 'sentiment_neutral': 0}
last_bot_answer = ""


# Загрузка словаря тональности
def load_sentiment_dict(csv_path='kartaslovsent.csv'):
    """Загрузка словаря тональности из CSV файла"""
    try:
        df = pd.read_csv(csv_path, sep=';')
        sentiment_dict = {}
        for _, row in df.iterrows():
            word = str(row['term']).lower()
            value = float(row['value']) if pd.notna(row['value']) else 0.0
            sentiment_dict[word] = value
        print(f"✔ Загружено {len(sentiment_dict)} слов из словаря тональности")
        return sentiment_dict
    except Exception as e:
        print(f"⚠️ Не удалось загрузить словарь тональности: {e}")
        print("   Использую резервный словарь")
        return {
            'хорошо': 0.5, 'отлично': 0.8, 'прекрасно': 0.7, 'замечательно': 0.7,
            'плохо': -0.5, 'ужасно': -0.8, 'отвратительно': -0.7, 'неудачно': -0.4,
            'люблю': 0.7, 'ненавижу': -0.7, 'спасибо': 0.3, 'благодарю': 0.3,
            'нормально': 0.0, 'так себе': -0.2, 'неплохо': 0.2
        }


sentiment_dict = load_sentiment_dict('kartaslovsent.csv')

# Инициализация лемматизатора и NER
morph = pymorphy2.MorphAnalyzer()

segmenter = Segmenter()
ner_tagger = NewsNERTagger(NewsEmbedding())


# Вспомагательные функции
def lemmatize_phrase(phrase: str) -> str:
    """Лемматизация фразы через pymorphy2"""
    words = phrase.split()
    lemmas = []
    for w in words:
        try:
            p = morph.parse(w)[0]
            lemmas.append(p.normal_form)
        except:
            lemmas.append(w)
    return ' '.join(lemmas)


def clear_phrase(phrase: str) -> str:
    """Очистка ввода + лемматизация"""
    phrase = phrase.lower()
    phrase = re.sub(r'[^а-яёa-z0-9\s\-]', '', phrase)
    phrase = re.sub(r'\s+', ' ', phrase).strip()
    phrase = lemmatize_phrase(phrase)
    return phrase


def analyze_sentiment(text: str) -> tuple:
    """Анализ тональности текста"""
    words = clear_phrase(text).split()
    if not words:
        return 'neutral', 0.0

    scores = [sentiment_dict.get(w, 0.0) for w in words]
    avg_score = sum(scores) / len(scores)

    if avg_score > 0.2:
        return 'positive', avg_score
    elif avg_score < -0.2:
        return 'negative', avg_score
    else:
        return 'neutral', avg_score


def spell_correction(word: str, candidates: list, max_dist: int = 2) -> str:
    """Исправление опечаток с помощью расстояния Левенштейна"""
    if not candidates:
        return word
    best = candidates[0]
    best_dist = nltk.edit_distance(word, best)
    for cand in candidates[1:]:
        dist = nltk.edit_distance(word, cand)
        if dist < best_dist:
            best_dist = dist
            best = cand
    return best if best_dist <= max_dist else word


# Информация о музыкальных и нструментах
INSTRUMENTS_DB = {
    'гитара': {
        'what': 'Гитара — струнный щипковый музыкальный инструмент. Звук извлекается щипком или ударом по струнам.',
        'types': 'Акустическая, классическая, электрогитара, бас-гитара, укулеле, полуакустическая.',
        'our_products': 'Акустическая гитара Yamaha F310 (8500 руб.), электрогитара Squier Affinity (24500 руб.), укулеле Hora (2500 руб.).',
        'prices': 'От 2500 руб. (укулеле) до 50000 руб. (профессиональные электрогитары).',
        'differences': 'Акустическая громче и не требует усилителя. Электрогитара даёт больше возможностей для эффектов, нужен комбоусилитель. Классическая имеет нейлоновые струны, мягче для пальцев.',
        'recommendations': 'Для начинающих — классическая или акустическая гитара до 10000 руб. Для рока — электрогитара.'
    },
    'скрипка': {
        'what': 'Скрипка — смычковый струнный инструмент высокого регистра. Имеет 4 струны.',
        'types': 'Акустическая, электрическая. Размеры: 1/8, 1/4, 1/2, 3/4, 4/4.',
        'our_products': 'Скрипка ученическая Cremona (7500 руб.), скрипка электрическая Yamaha YEV (35000 руб.).',
        'prices': 'От 7000 руб. (ученические) до 50000 руб. (профессиональные).',
        'differences': 'Электрическая скрипка тише, её можно подключать к усилителю и использовать эффекты. Акустическая звучит естественно.',
        'recommendations': 'Для начинающих — акустическая скрипка размер 4/4 в комплекте со смычком и канифолью.'
    },
    'пианино': {
        'what': 'Пианино — клавишный струнный инструмент с молоточковой механикой. Бывает акустическое и цифровое.',
        'types': 'Акустическое (кабинетное), рояль, цифровое пианино, синтезатор, MIDI-клавиатура.',
        'our_products': 'Цифровое пианино Casio CDP-S150 (35000 руб.), синтезатор Yamaha PSR-E373 (18000 руб.).',
        'prices': 'От 15000 руб. (синтезаторы) до 150000 руб. (акустические пианино).',
        'differences': 'Цифровое пианино компактнее, не требует настройки, есть наушники. Акустическое — натуральное звучание, но дороже и тяжелее.',
        'recommendations': 'Для квартиры — цифровое пианино с полноразмерной клавиатурой. Для обучения — Casio или Yamaha.'
    },
    'барабаны': {
        'what': 'Барабаны — ударная установка, состоящая из тарелок, малого барабана, томов и бас-барабана.',
        'types': 'Акустическая установка, электронная установка, перкуссия (конги, бонго, джембе).',
        'our_products': 'Электронная установка Roland TD-1K (35000 руб.), акустическая Yamaha Rydeen (45000 руб.).',
        'prices': 'От 25000 руб. (электронные) до 100000 руб. (профессиональные акустические).',
        'differences': 'Электронная — тихая, компактная, есть метроном и обучающие функции. Акустическая — громкая, требует звукоизоляции.',
        'recommendations': 'Для дома — электронная установка. Для репетиций и концертов — акустическая.'
    },
    'труба': {
        'what': 'Труба — медный духовой инструмент с ярким, звонким звуком. Имеет 3 вентиля.',
        'types': 'Труба си-бемоль, труба до, пикколо-труба, корнет.',
        'our_products': 'Труба студенческая Stagg TR-205 (12000 руб.), труба профессиональная Yamaha YTR-2330 (45000 руб.).',
        'prices': 'От 10000 руб. (ученические) до 80000 руб. (профессиональные).',
        'differences': 'Студенческие трубы легче, с меньшим сопротивлением. Профессиональные — лучше звук, дороже материалы.',
        'recommendations': 'Для начинающих — труба си-бемоль с комплектом мундштуков.'
    },
    'арфа': {
        'what': 'Арфа — щипковый струнный инструмент с треугольной рамой. Используется в оркестровой и народной музыке.',
        'types': 'Концертная арфа, кельтская (ирландская) арфа, леверсная арфа.',
        'our_products': 'Кельтская арфа Hora (25000 руб.), леверсная арфа 27 струн (55000 руб.).',
        'prices': 'От 20000 руб. (кельтские малые арфы) до 300000 руб. (концертные).',
        'differences': 'Кельтская арфа легче, меньше струн. Леверсная позволяет перестраивать тональность.',
        'recommendations': 'Для начала — кельтская арфа на 22-27 струн.'
    }
}

KNOWN_INSTRUMENTS = list(INSTRUMENTS_DB.keys())
INSTRUMENT_VARIANTS = {
    'гитар': 'гитара', 'гитару': 'гитара', 'гитары': 'гитара',
    'скрипк': 'скрипка', 'скрипку': 'скрипка', 'скрипки': 'скрипка',
    'пианин': 'пианино', 'пианину': 'пианино', 'пианины': 'пианино', 'рояль': 'пианино',
    'барабан': 'барабаны', 'барабаны': 'барабаны', 'барабанов': 'барабаны',
    'труб': 'труба', 'трубу': 'труба', 'трубы': 'труба',
    'арф': 'арфа', 'арфу': 'арфа', 'арфы': 'арфа'
}

UNKNOWN_INSTRUMENTS = ['саксофон', 'флейта', 'виолончель', 'контрабас', 'кларнет',
                       'гобой', 'валторна', 'тромбон', 'ксилофон', 'гармонь', 'бубен', 'бубна']


# Ответ на вопрос об инструменте
def get_instrument_info_by_question(instrument, question):
    """ Возвращает информацию об инструменте в зависимости от типа вопроса. """
    if instrument not in INSTRUMENTS_DB:
        return None

    info = INSTRUMENTS_DB[instrument]
    question_lower = question.lower()

    # Варианты названия инструмента (единственное и множественное число)
    #instrument_variants = [instrument]
    #if instrument == 'барабаны':
       # instrument_variants.append('барабан')

    instrument_variants_for_check = [instrument]
    # Добавляем все варианты написания для этого инструмента
    for variant, correct in INSTRUMENT_VARIANTS.items():
        if correct == instrument:
            instrument_variants_for_check.append(variant)

    instrument_in_question = any(var in question_lower for var in instrument_variants_for_check)

    #instrument_in_question = any(var in question_lower for var in instrument_variants)

    # 1. Вопросы о том, что это такое (самые приоритетные)
    if re.search(
            r'(что такое|что это|определение|что собой представлять|это что|рассказать о|рассказать про|информация о|подробнее о)',
            question_lower) and instrument_in_question:
        return f"{instrument.capitalize()} — {info['what']}\n{info['recommendations']}..."

    # 2. Вопросы о видах/типах
    elif re.search(r'(какой бывать|вид|тип|разновидность|какой есть|какой вид|какой тип)',
                   question_lower) and instrument_in_question:
        return f"Виды {instrument}: {info['types']}"

    # 3. Вопросы о наличии в магазине
    elif re.search(
            r'(какой продавать|что есть в магазин|какой у вы есть|в наличие|продаётся|купить можно|ассортимент|какой модель)',
            question_lower) and instrument_in_question:
        return f"В нашем магазине: {info['our_products']}"

    # 4. Вопросы о ценах
    elif re.search(r'(сколько стоит|цена|стоимость|почём|рублей|руб)', question_lower) and instrument_in_question:
        return f"Цены на {instrument}: {info['prices']}"

    # 5. Вопросы об отличиях
    elif re.search(r'(чем отличается|отличие|разница|в чём разница|чем различаются|особенность|сравнение)',
                   question_lower) and instrument_in_question:
        return f"Отличия: {info['differences']}"

    # 6. Вопросы о советах / что выбрать
    elif re.search(
            r'(что выбрать|совет|рекомендуешь|что лучше|какой взять|какой купить|для начинающий|новичок|что посоветуешь)',
            question_lower) and instrument_in_question:
        return f"Совет: {info['recommendations']}"

    # 7. Общий вопрос без уточнения
    elif len(question_lower.strip().split()) <= 4 and instrument_in_question:
        return f"{instrument.capitalize()} — {info['what']}\n{info['recommendations']}..."

    # 8. Если не распознали тип вопроса – выдаём полную информацию
    else:
        return (f"{instrument.capitalize()}:\n"
                f"▸ Что это: {info['what']}\n"
                f"▸ Виды: {info['types']}\n"
                f"▸ В нашем магазине: {info['our_products']}\n"
                f"▸ Цены: {info['prices']}\n"
                f"▸ Отличия: {info['differences']}\n"
                f"▸ Совет: {info['recommendations']}")


def get_instrument_info_full(instrument):
    """Полная информация об инструменте """
    if instrument in INSTRUMENTS_DB:
        info = INSTRUMENTS_DB[instrument]
        return (f"{instrument.capitalize()}:\n"
                f"▸ Что это: {info['what']}\n"
                f"▸ Виды: {info['types']}\n"
                f"▸ В нашем магазине: {info['our_products']}\n"
                f"▸ Цены: {info['prices']}\n"
                f"▸ Отличия: {info['differences']}\n"
                f"▸ Совет: {info['recommendations']}")
    else:
        available = ", ".join(KNOWN_INSTRUMENTS)
        return (f"Извините, в нашем магазине не продаются такие инструменты. "
                f"Мы предлагаем: {available}. Спросите подробнее о любом из них!")


def compare_instruments(instr1, instr2):
    if instr1 in INSTRUMENTS_DB and instr2 in INSTRUMENTS_DB:
        return (f"Сравнение {instr1} и {instr2}:\n"
                f"{instr1}: {INSTRUMENTS_DB[instr1]['differences']}\n"
                f"{instr2}: {INSTRUMENTS_DB[instr2]['differences']}\n"
                f"Выбор зависит от ваших предпочтений и бюджета. Могу помочь подобрать!")
    else:
        return "Извините, я могу сравнить только инструменты из нашего ассортимента: " + ", ".join(KNOWN_INSTRUMENTS)


# Конфигурация
BOT_CONFIG = {
    'intents': {
        'hello': {
            'examples': ['привет', 'добрый день', 'здравствуйте', 'хай', 'здарова', 'доброе утро', 'здрасьте'],
            'responses': [
                'Здравствуйте! Я бот-консультант по музыкальным инструментам. Спрашивайте о гитаре, скрипке, пианино, барабанах, трубе или арфе!',
                'Привет! Чем могу помочь?'],
            'theme_gen': None, 'theme_app': None
        },
        'how_are_you': {
            'examples': ['как дела', 'как настроение', 'как жизнь', 'что нового', 'как поживаешь'],
            'responses': [
                'Нормально, спасибо. А у тебя?',
                'Отлично! Готов ответить на ваши вопросы о музыкальных инструментах.'],
            'theme_gen': None, 'theme_app': None
        },
        'user_name': {
            'examples': ['как тебя зовут', 'как зовут', 'твоё имя', 'как твоё имя', 'кто ты'],
            'responses': [
                'Меня зовут Музбот! Я консультант по музыкальным инструментам.',
                'Я Орфей, ваш виртуальный помощник в мире музыки!'],
            'theme_gen': None, 'theme_app': None
        },
        'bye': {
            'examples': ['пока', 'до свидания', 'всего хорошего', 'выход', 'прощай', 'удачи', 'до встречи'],
            'responses': ['До свидания! Заходите ещё за инструментами.', 'Всего доброго! Успехов в музыке!'],
            'theme_gen': None, 'theme_app': None
        },
        'instrument_info': {
            'examples': ['расскажи о гитаре', 'что такое скрипка', 'информация о пианино', 'расскажи про барабаны',
                         'что ты знаешь о трубе', 'арфа подробности'],
            'responses': [],
            'theme_gen': None, 'theme_app': None
        },
        'instrument_compare': {
            'examples': ['чем отличается гитара от скрипки', 'гитара или пианино', 'сравни барабаны и трубу',
                         'что лучше арфа или гитара', 'сравнение'],
            'responses': [],
            'theme_gen': None, 'theme_app': None
        },
        'price_inquiry': {
            'examples': ['сколько стоит гитара', 'цена скрипки', 'стоимость пианино', 'почём барабаны', 'труба цена',
                         'арфа сколько', 'цены на гитары'],
            'responses': [],
            'theme_gen': 'price_topic', 'theme_app': None
        },
        'availability': {
            'examples': ['есть ли гитары', 'скрипка в наличии', 'пианино можно купить', 'барабаны есть',
                         'труба в магазине', 'арфа продаётся'],
            'responses': [],
            'theme_gen': 'availability_topic', 'theme_app': None
        },
        'buy_intent': {
            'examples': ['хочу купить гитару', 'где купить скрипку', 'заказать пианино', 'купить барабаны',
                         'трубу приобрести', 'арфу заказать', 'оформлю заказ'],
            'responses': [
                'Отлично! Для оформления заказа напишите, какой инструмент вас интересует, и я свяжу вас с менеджером.',
                'Хороший выбор! Могу отправить ссылку на каталог. Какой инструмент рассматриваете?'],
            'theme_gen': 'buying_process', 'theme_app': None
        },
        'instrument_types': {
            'examples': ['какие бывают гитары', 'виды скрипок', 'типы пианино', 'разновидности барабанов',
                         'какие виды труб', 'какие арфы бывают', 'виды гитар'],
            'responses': [],
            'theme_gen': None, 'theme_app': None
        },
        'instrument_differences': {
            'examples': ['чем отличается акустика от классики', 'отличия скрипок', 'разница между пианино и роялем'],
            'responses': [],
            'theme_gen': None, 'theme_app': None
        },
        'recommend_instrument': {
            'examples': ['что посоветуешь', 'какой инструмент выбрать', 'для начинающих что лучше',
                         'с чего начать учиться', 'что купить новичку', 'что лучше для старта'],
            'responses': ['Для новичков рекомендую укулеле или классическую гитару. А какой жанр вам нравится?',
                          'Если впервые берёте инструмент, присмотритесь к синтезатору с подсветкой клавиш или акустической гитаре.'],
            'theme_gen': 'recommendation_topic', 'theme_app': None
        },
        'thanks': {
            'examples': ['спасибо', 'благодарю', 'отлично', 'хорошо', 'понятно', 'ясно'],
            'responses': ['Пожалуйста! Рад помочь.', 'Всегда к вашим услугам!'],
            'theme_gen': None, 'theme_app': None
        },
        'help': {
            'examples': ['помощь', 'что ты умеешь', 'команды', 'список команд', 'что можешь'],
            'responses': [
                'Я умею:\n• рассказывать о гитаре, скрипке, пианино, барабанах, трубе, арфе\n• сравнивать инструменты\n• сообщать цены и наличие\n• рекомендовать инструменты\n• озвучивать последний ответ по команде /озвучь\n• распознавать голос по команде *\nПросто спросите!'],
            'theme_gen': None, 'theme_app': None
        }
    },
    'failure_phrases': [
        'Не понял, перефразируйте, пожалуйста.',
        'Я ещё учусь. Задавайте вопросы о гитаре, скрипке, пианино, барабанах, трубе или арфе.',
        'Попробуйте спросить иначе, например: "расскажи о гитаре" или "сколько стоит пианино".'
    ]
}

AD_PHRASES = [
    "Кстати, у нас сейчас скидка 15% на акустические гитары!",
    "Посмотрите новую коллекцию скрипок – ручная работа!",
    "Синтезатор Casio с функцией обучения – в подарок наушники!",
    "Электронные барабаны Roland – тихие, компактные, обучающие. Идеально для дома!",
    "Трубы Stagg и Yamaha – от ученических до профессиональных. Подберём под любой бюджет!",
    "Арфы из массива дерева – звук как в оркестре! У нас есть кельтские и леверсные."
]


# Обучение классификатора намерений
def train_intent_classifier():
    X_text = []
    y = []
    for intent, intent_data in BOT_CONFIG['intents'].items():
        for ex in intent_data['examples']:
            ex_clean = clear_phrase(ex)
            if ex_clean:
                X_text.append(ex_clean)
                y.append(intent)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5))
    X = vectorizer.fit_transform(X_text)
    clf = LinearSVC(random_state=42)
    clf.fit(X, y)
    return vectorizer, clf


# Загрузка датасета диалогов
def load_dialogues(file_path='dialogues.txt'):
    if not os.path.exists(file_path):
        print("⚠️ Файл dialogues.txt не найден. Работаем без датасета.")
        return {}
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    dialogues_str = content.strip().split('\n\n')
    dialogues = []
    for block in dialogues_str:
        lines = block.split('\n')
        if len(lines) >= 2:
            q = re.sub(r'^>\s*', '', lines[0].strip())
            a = re.sub(r'^>\s*', '', lines[1].strip())
            q_clean = clear_phrase(q)
            if q_clean:
                dialogues.append([q_clean, a])
    structured = {}
    for q, a in dialogues:
        words = set(q.split())
        for w in words:
            structured.setdefault(w, []).append([q, a])
    for w in structured:
        structured[w] = structured[w]
    return structured


# Глобальные переменные
hist_theme = []
message_counter = 0
vectorizer = None
clf = None
dialogues_struct = {}


def classify_intent_with_theme(replica_clean):
    global hist_theme
    pred_intent = clf.predict(vectorizer.transform([replica_clean]))[0]
    for ex in BOT_CONFIG['intents'][pred_intent]['examples']:
        ex_clean = clear_phrase(ex)
        if not ex_clean:
            continue
        dist = nltk.edit_distance(replica_clean, ex_clean)
        if dist / len(ex_clean) <= 0.4:
            intent_data = BOT_CONFIG['intents'][pred_intent]
            if intent_data.get('theme_gen'):
                new_theme = intent_data['theme_gen']
                if new_theme not in hist_theme:
                    hist_theme.insert(0, new_theme)
                    if len(hist_theme) > HIST_THEME_LEN:
                        hist_theme.pop()
            return pred_intent
    return None


def generate_answer_from_dialogues(replica_clean):
    if not dialogues_struct:
        return None
    words = set(replica_clean.split())
    candidates = []
    for w in words:
        if w in dialogues_struct:
            candidates.extend(dialogues_struct[w])
    seen = set()
    unique = []
    for q, a in candidates:
        if (q, a) not in seen:
            seen.add((q, a))
            unique.append((q, a))
    best = None
    best_score = 0.0
    for q, a in unique:
        if abs(len(replica_clean) - len(q)) / max(len(q), 1) < 0.3:
            dist = nltk.edit_distance(replica_clean, q)
            sim = 1 - (dist / max(len(q), 1))
            if sim > best_score:
                best_score = sim
                best = a
    return best


def get_advertisement():
    global hist_theme, message_counter
    music_themes = ['guitar_topic', 'piano_topic', 'drums_topic', 'buying_process', 'recommendation_topic',
                    'price_topic', 'availability_topic']
    if message_counter >= 3 and message_counter % 5 == 2 and any(t in music_themes for t in hist_theme):
        return random.choice(AD_PHRASES)
    return None


def extract_instrument_from_text(text):
    """Извлечение названия инструмента из текста с учётом опечаток"""
    # Проверка на известные инструменты
    for instr in KNOWN_INSTRUMENTS:
        if instr in text:
            return instr

    # Проверка по началу слова (для неполных слов)
    words = text.split()
    for word in words:
        if len(word) < 3:
            continue
        for instr in KNOWN_INSTRUMENTS:
            if instr.startswith(word) or word.startswith(instr):
                return instr

    # Проверка на варианты написания
    for variant, correct in INSTRUMENT_VARIANTS.items():
        if variant in text:
            return correct

    # Проверка на неизвестные инструменты
    for unknown in UNKNOWN_INSTRUMENTS:
        if unknown in text:
            return unknown

    # Исправление опечаток
    words = text.split()
    for word in words:
        if len(word) < 3:
            continue
        corrected = spell_correction(word, KNOWN_INSTRUMENTS + list(INSTRUMENT_VARIANTS.keys()) + UNKNOWN_INSTRUMENTS, max_dist=2)
        if corrected in KNOWN_INSTRUMENTS:
            return corrected
        if corrected in INSTRUMENT_VARIANTS:
            return INSTRUMENT_VARIANTS[corrected]
        if corrected in UNKNOWN_INSTRUMENTS:
            return corrected

    return None

def extract_two_instruments(text):
    found = []
    # Поиск по точным названиям
    for instr in KNOWN_INSTRUMENTS:
        if instr in text:
            if instr not in found:
                found.append(instr)

    # Поиск по вариантам написания (разные падежи)
    for variant, correct in INSTRUMENT_VARIANTS.items():
        if variant in text and correct not in found:
            found.append(correct)

    return found[:2]


# Основная функция
def bot_response(replica):
    global message_counter, STATS, last_bot_answer, hist_theme

    # Анализ тональности
    sentiment, sentiment_score = analyze_sentiment(replica)
    STATS[f'sentiment_{sentiment}'] = STATS.get(f'sentiment_{sentiment}', 0) + 1

    # Очистка ввода
    replica_clean = clear_phrase(replica)
    if not replica_clean:
        answer = random.choice(BOT_CONFIG['failure_phrases'])
        last_bot_answer = answer
        return answer

    # Сравнение инструментов
    comparison_keywords = ['сравни', 'сравнение', 'отличается', 'отличия', 'разница', 'или', 'против', 'vs']
    has_comparison = any(keyword in replica_clean for keyword in comparison_keywords)

    two_instr = extract_two_instruments(replica_clean)

    if len(two_instr) >= 2 and has_comparison:
        unknown_instruments = [instr for instr in two_instr if instr not in KNOWN_INSTRUMENTS]

        if unknown_instruments:
            available = ", ".join(KNOWN_INSTRUMENTS)
            answer = (f"Извините, я могу сравнить только инструменты из нашего ассортимента: {available}. "
                      f"'{', '.join(unknown_instruments)}' нет в нашем магазине.")
            STATS['failure'] += 1
        else:
            answer = compare_instruments(two_instr[0], two_instr[1])
            STATS['instrument_info'] += 1

        last_bot_answer = answer
        return answer

    # Проверка на известность инструментов
    instrument = extract_instrument_from_text(replica_clean)

    if instrument:
        if instrument in KNOWN_INSTRUMENTS:
            question_types = {
                'what_is': ['что такое', 'что это', 'определение', 'что собой', 'расскажи о', 'расскажи про',
                            'информация о', 'подробнее о', 'опиши', 'объясни'],
                'types': ['какие бывают', 'виды', 'типы', 'разновидности', 'какие есть', 'какие виды', 'какие типы'],
                'availability': ['какие продаются', 'что есть в магазине', 'какие у вас есть', 'в наличии',
                                 'продаётся', 'купить можно', 'ассортимент', 'какие модели'],
                'price': ['сколько стоит', 'цена', 'стоимость', 'почём', 'рублей', 'руб', 'цены'],
                'differences': ['чем отличается', 'отличия', 'разница', 'в чём разница', 'чем различаются',
                                'особенности', 'сравнение'],
                'recommendations': ['что выбрать', 'совет', 'рекомендуешь', 'что лучше', 'какую взять',
                                    'какой купить', 'для начинающих', 'новичку', 'что посоветуешь', 'какую купить']
            }

            question_type = None
            for q_type, keywords in question_types.items():
                if any(keyword in replica_clean for keyword in keywords):
                    question_type = q_type
                    break

            if not question_type and len(replica_clean.split()) <= 4:
                question_type = 'what_is'

            if question_type:
                answer = get_instrument_info_by_question(instrument, replica_clean)
            else:
                answer = get_instrument_info_full(instrument)

            STATS['instrument_info'] += 1
            last_bot_answer = answer
            return answer

        elif instrument in UNKNOWN_INSTRUMENTS:
            # Неизвестный инструмент
            available = ", ".join(KNOWN_INSTRUMENTS)
            answer = (f"Извините, в нашем магазине не продаются инструменты типа '{instrument}'. "
                      f"Мы предлагаем только: {available}. "
                      f"Спросите подробнее о любом из них!")
            STATS['failure'] += 1
            last_bot_answer = answer
            return answer
        else:
            # Может быть опечатка известного инструмента
            available = ", ".join(KNOWN_INSTRUMENTS)

            # Проверяем, не является ли это опечаткой известного инструмента
            corrected = spell_correction(instrument, KNOWN_INSTRUMENTS, max_dist=2)
            if corrected != instrument and corrected in KNOWN_INSTRUMENTS:
                answer = (f"Возможно, вы имели в виду '{corrected}'? "
                          f"Давайте я расскажу о нём:\n\n"
                          f"{get_instrument_info_by_question(corrected, replica_clean)}")
                STATS['instrument_info'] += 1
            else:
                answer = (f"Извините, я не знаю инструмент '{instrument}'. "
                          f"Я могу рассказать о: {available}. "
                          f"Спросите подробнее о любом из них!")
                STATS['failure'] += 1

            last_bot_answer = answer
            return answer

    # Второстепенные вопросы
    if re.search(r'(сколько стоят|какие цены|почём инструменты|стоимость инструментов)', replica_clean):
        answer = "Цены на наши инструменты:\n" + \
                 "\n".join([f"• {inst}: {info['prices']}" for inst, info in INSTRUMENTS_DB.items()])
        STATS['intent'] += 1
        last_bot_answer = answer
        return answer

    if re.search(r'(что есть в наличии|какие инструменты есть|ассортимент магазина|что продаётся)', replica_clean):
        answer = "В нашем магазине представлены:\n" + \
                 "\n".join([f"• {inst}: {info['our_products']}" for inst, info in INSTRUMENTS_DB.items()])
        STATS['intent'] += 1
        last_bot_answer = answer
        return answer

    if re.search(
            r'(что посоветуешь|какой инструмент выбрать|для начинающих что лучше|с чего начать|что купить новичку)',
            replica_clean):
        answer = random.choice(BOT_CONFIG['intents'].get('recommend_instrument', {}).get('responses',
                                                                                         [
                                                                                             'Для новичков рекомендую укулеле или классическую гитару. Какой жанр вам нравится?']))
        STATS['intent'] += 1
        last_bot_answer = answer
        return answer

    # Классификация намерений
    intent = classify_intent_with_theme(replica_clean)
    answer = None

    if intent:
        if intent in ['price_inquiry', 'availability', 'instrument_types', 'instrument_differences']:
            instr = extract_instrument_from_text(replica_clean)
            if instr and instr in INSTRUMENTS_DB:
                answer = get_instrument_info_by_question(instr, replica_clean)

        if not answer:
            answers = BOT_CONFIG['intents'].get(intent, {}).get('responses', [])
            if answers:
                answer = random.choice(answers)
                STATS['intent'] += 1

    # Ответ из датасета
    if not answer:
        answer = generate_answer_from_dialogues(replica_clean)
        if answer:
            STATS['dialog'] += 1

    # Заглушка
    if not answer:
        answer = random.choice(BOT_CONFIG['failure_phrases'])
        STATS['failure'] += 1

    # Реклама
    adv = get_advertisement()
    if adv:
        answer += "\n\n" + adv

    message_counter += 1
    last_bot_answer = answer
    return answer


# Голосовые функции
def speak_text(text):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            tmp_path = tmp.name
        tts = gTTS(text, lang='ru')
        tts.save(tmp_path)
        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)
        pygame.mixer.music.unload()
        os.unlink(tmp_path)
    except Exception as e:
        print(f"⚠️ Ошибка озвучивания: {e}")


def get_voice_input():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Слушаю... Говорите!")
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            text = recognizer.recognize_google(audio, language='ru-RU')
            print(f"Вы сказали: {text}")
            return text
        except sr.WaitTimeoutError:
            print("Время ожидания истекло. Попробуйте ещё раз.")
            return None
        except sr.UnknownValueError:
            print("Не удалось распознать речь. Попробуйте ещё раз.")
            return None
        except Exception as e:
            print(f"Ошибка распознавания: {e}")
            return None

def main():
    global vectorizer, clf, dialogues_struct, message_counter, hist_theme

    print("\n" + "=" * 50)
    print("МУЗЫКАЛЬНЫЙ БОТ-КОНСУЛЬТАНТ")
    print("=" * 50)
    print("\nЯ могу рассказать о гитаре, скрипке, пианино, барабанах, трубе, арфе.")
    print("Спрашивайте о ценах, наличии, сравнениях.")
    print("\nДля голосового ввода нажмите * (звёздочку) и скажите фразу")
    print("Для озвучивания последнего ответа введите /озвучь")
    print("Для просмотра статистики введите /статистика")
    print("Введите 'пока' или 'выход' для завершения.\n")

    vectorizer, clf = train_intent_classifier()
    dialogues_struct = load_dialogues('dialogues.txt')

    message_counter = 0
    hist_theme = []

    while True:
        user_input = input("Вы: ").strip()

        if user_input.lower() in ['пока', 'выход', 'до свидания', 'прощай', 'quit', 'exit', 'до встречи']:
            reply = bot_response(user_input)
            print("Бот:", reply)
            break

        if user_input == '*':
            voice_text = get_voice_input()
            if voice_text:
                user_input = voice_text
            else:
                continue

        if user_input == '/озвучь':
            if last_bot_answer:
                print("🔊 Бот озвучивает последнее сообщение...")
                speak_text(last_bot_answer)
            else:
                print("Бот: Пока нечего озвучивать. Сначала что-нибудь спросите.")
            continue

        if user_input == '/статистика':
            print("\nСТАТИСТИКА РАБОТЫ:")
            print(f"Ответы по намерениям: {STATS['intent']}")
            print(f"Ответы из датасета: {STATS['dialog']}")
            print(f"Ответы заглушкой: {STATS['failure']}")
            print(f"Ответы по базе инструментов: {STATS['instrument_info']}")
            print(f"\nАнализ тональности:")
            total_sent = (STATS.get('sentiment_positive', 0) +
                          STATS.get('sentiment_negative', 0) +
                          STATS.get('sentiment_neutral', 0))
            if total_sent > 0:
                print(
                    f"Позитивных сообщений: {STATS.get('sentiment_positive', 0)} ({STATS.get('sentiment_positive', 0) / total_sent * 100:.1f}%)")
                print(
                    f"Негативных сообщений: {STATS.get('sentiment_negative', 0)} ({STATS.get('sentiment_negative', 0) / total_sent * 100:.1f}%)")
                print(
                    f"Нейтральных сообщений: {STATS.get('sentiment_neutral', 0)} ({STATS.get('sentiment_neutral', 0) / total_sent * 100:.1f}%)")
            print()
            continue

        if not user_input:
            continue

        reply = bot_response(user_input)
        print("Бот:", reply)

    print("\nИТОГОВАЯ СТАТИСТИКА:")
    print(f"Ответы по намерениям: {STATS['intent']}")
    print(f"Ответы из датасета: {STATS['dialog']}")
    print(f"Ответы заглушкой: {STATS['failure']}")
    print(f"Ответы по базе инструментов: {STATS['instrument_info']}")


if __name__ == '__main__':
    main()
