
# Частина 1 — Підготовка даних і вибір інструментів

## 1.1 Завантаження і підготовка датасету

### Мета: завантажити датасет, вибрати і отримати ембеддинги.

### Вивід виконання `scripts/01_prepare_data.py`

``` text
Читаємо датасет: 10000it [00:00, 23709.40it/s]

Завантажено статей:10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'BalázsC., BergerE. L., NadolskyP. M., YuanC. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено вdata/arxiv_subset.parquet
```



## 1.2. Вибір інструментів

### 1. Порівняння Pinecone, Qdrant та Chroma

**Pinecone** — це повністю керована хмарна векторна база даних (DBaaS) з пропрієтарною ліцензією, яка не передбачає локального розгортання (self-hosted). Вона знімає з розробника задачі налаштування інфраструктури, шардування та масштабування, пропонуючи низьку затримку (latency) і високу пропускну здатність «з коробки». **Qdrant** має відкритий вихідний код (ліцензія Apache 2.0), написана мовою Rust і підтримує як власне розгортання через Docker/Kubernetes, так і хмарний варіант (Qdrant Cloud). Завдяки архітектурі на Rust та оптимізованій роботі з пам’яттю і фільтрацією метаданих (HNSW + payload indexing), Qdrant забезпечує найвищу продуктивність і гнучкість налаштувань серед систем із відкритим кодом. **Chroma** також є open-source проєктом (ліцензія Apache 2.0), орієнтованим на легкість інтеграції у Python-пайплайни (працює in-memory, на локальному диску або як клієнт-сервер). Вона поступається Pinecone і Qdrant у продуктивності на великих обсягах даних (мільйони векторів) та складній фільтрації, проте виграє у швидкості старту.

Вибір між цими БД залежить від масштабу та інфраструктурних вимог проєкту:
* **Chroma** доцільно обрати для швидкого прототипування, локальних експериментів, невеликих RAG-додатків (до сотень тисяч чанків) або хакатонів, де важливо підняти базу за дві хвилини без налаштування серверів.
* **Qdrant** ідеально підходить для продакшн-систем, де потрібен повний контроль над інфраструктурою, приватність даних (on-premise або власний VPC), висока швидкість пошуку зі складною фільтрацією за метаданими та відсутність прив’язки до конкретного хмарного провайдера.
* **Pinecone** варто обрати для комерційних SaaS-продуктів із непередбачуваним або великим навантаженням, де команда хоче сфокусуватися на бізнес-логіці, а не на підтримці кластерів, і готова платити за serverless-масштабування та гарантований SLA.

---

### 2. Вибір моделі `allenai/specter2_base` замість `all-MiniLM-L6-v2`

Універсальна модель `all-MiniLM-L6-v2` навчена переважно на загальнодоступних вебтекстах, форумах та парах «питання–відповідь» із розмірністю 384, тому вона гірше розрізняє вузькоспеціалізовану наукову термінологію, математичні концепції та міждисциплінарний контекст. Натомість **`allenai/specter2_base`** (розмірність 768) розроблена Allen Institute for AI спеціально для роботи з науковою літературою та розуміє зв’язки між науковими документами на рівні цитувань і тематичної близькості.

Згідно з офіційною карткою моделі на HuggingFace (`allenai/specter2_base`), вона навчена для таких задач:
> *"SPECTER2 is a family of models trained on scientific citations to produce task-specific representations of scientific documents... The base model (`specter2_base`) is trained on a larger corpus of scientific papers across 23 fields of study (S2ORC) using citation links as a signal of relatedness, and can be paired with task-specific adapters for tasks such as classification, regression, proximity/retrieval, and ad-hoc search."*

Використання `specter2_base` із розділювачем `[SEP]` між заголовком та анотацією дозволяє кодувати наукові статті саме в тому форматі, на якому модель оптимізувалася під час навчання.

---

### 3. Рекомендована метрика схожості та її вплив на створення індексу

У документації та картці моделі `allenai/specter2_base` для оцінки близькості векторів рекомендується використовувати **косинусну схожість (`cosine similarity`)** (або **скалярний добуток / `dot product`**, якщо вектори попередньо L2-нормалізовані). Оскільки модель навчалася на контрастивній функції втрат (triplet margin loss) для вимірювання семантичної близькості між документами, саме кут між векторами в 768-вимірному просторі найточніше відображає їхню тематичну схожість.

Правильний вибір метрики під час створення індексу в Pinecone (`metric="cosine"`) є критично важливим, оскільки метрика задається один раз на етапі ініціалізації індексу і визначає, як саме будуватиметься граф наближеного пошуку найближчих сусідів (ANN) та як обчислюватимуться скори (scores). Якщо обрати невідповідну метрику (наприклад, `euclidean` без нормалізації або неконсистентне порівняння), порядок ранжування результатів може спотворитися, а значення `score` матимуть іншу шкалу та інтерпретацію, що погіршить якість семантичного пошуку.


---

## 1.3. Генерація ембеддингів

### Вивід виконання `scripts/02_embed.py`

``` text
1. Завантаження датасету з data/arxiv_subset.parquet...
   Завантажено статей: 10000
2. Завантаження моделі allenai/specter2_base на пристрій 'cpu'...
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
config.json: 100%|██████████████████████████████████████████████████████████| 754/754 [00:00<00:00, 5.89MB/s]
D:\00_NoSQLandVDB\7\Kolesnik_Constantine_nosql_2\.venv\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\a\.cache\huggingface\hub\models--allenai--specter2_base. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
pytorch_model.bin: 100%|██████████████████████████████████████████████████| 440M/440M [00:13<00:00, 33.3MB/s]
tokenizer_config.json: 100%|████████████████████████████████████████████████| 453/453 [00:00<00:00, 4.41MB/s]
vocab.txt: 228kB [00:00, 6.11MB/s]
tokenizer.json: 717kB [00:00, 23.1MB/s]
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
special_tokens_map.json: 100%|██████████████████████████████████████████████| 125/125 [00:00<00:00, 1.24MB/s]
3. Генерація ембеддингів (batch_size=64, normalize=True)...
model.safetensors: 100%|██████████████████████████████████████████████████| 440M/440M [00:12<00:00, 36.1MB/s]
Batches: 100%|█████████████████████████████████████████████████████████████| 157/157 [41:23<00:00, 15.82s/it]
Batches: 100%|█████████████████████████████████████████████████████████████| 157/157 [41:23<00:00,  2.84s/it]
4. Валідація результатів:
   Форма масиву (shape): (10000, 768)
   Тип даних (dtype):    float32
   Мінімальна L2-норма:  1.000000
   Максимальна L2-норма: 1.000000

5. Готово! Ембеддинги збережено у 'embeddings\embeddings.npy' (29.30 МБ).
```



### Чому для нормалізованих векторів `cosine similarity` та `dot product` математично еквівалентні?

За визначенням, **косинусна схожість** між двома ненульовими векторами $\mathbf{a}$ та $\mathbf{b}$ у $n$-вимірному просторі обчислюється як відношення їхнього скалярного добутку до добутку їхніх евклідових довжин (L2-норм):

$$\mathrm{cosine\text{-}similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2}$$

Коли ми застосовуємо L2-нормалізацію (`normalize_embeddings=True`), кожен вектор масштабується так, щоб його евклідова норма дорівнювала одиниці:

$$\|\mathbf{a}\|_2 = 1, \quad \|\mathbf{b}\|_2 = 1$$

Підставляючи одиничні норми у формулу косинусної схожості, отримуємо:

$$\mathrm{cosine\text{-}similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{1 \cdot 1} = \mathbf{a} \cdot \mathbf{b} = \mathrm{dot\text{-}product}(\mathbf{a}, \mathbf{b})$$

#### Практичний наслідок для векторних баз даних:
* **Однакове ранжування та значення скорів:** для одиничних векторів обидві метрики повертають ідентичні числа в діапазоні $[-1, 1]$ і дають абсолютно однаковий порядок результатів пошуку.
* **Вища продуктивність на етапі запиту:** під час пошуку з метрикою `dotproduct` базі даних не потрібно щоразу обчислювати квадратні корені та виконувати ділення на норми векторів — достатньо лише перемножити та просумувати координати (операція, яка апаратно прискорюється через SIMD/AVX-інструкції процесора), що зменшує затримку пошуку на великих індексах.


 # Частина 2 — Завантаження даних і метадані

### Вивід виконання `scripts/03_load_to_pinecone.py`

``` text
1. Завантаження датасету та ембеддингів...
   Готово до завантаження: 10000 записів (розмірність 768).

2. Підключення до Pinecone та перевірка індексу 'arxiv-papers'...
   Створення нового serverless-індексу 'arxiv-papers' (dim=768, metric=cosine)...
   Індекс успішно створено та готовий до роботи!

3. Батчеве завантаження векторів із метаданими (batch_size=100)...
   Upsert batches: 100%|██████████████████████████████████████████████████████| 100/100 [01:20<00:00, 1.24it/s]

4. Очікування синхронізації статистики індексу...

5. Статистика індексу (describe_index_stats):
   {'dimension': 768,
    'index_fullness': 0.0,
    'namespaces': {'': {'vector_count': 10000}},
    'total_vector_count': 10000}
```

![Завантаження даних і метадані](images/step1_embed.png)

# Частина 3 — Пошукові запити

### Вивід виконання `scripts/04_search.py`

``` text

Ініціалізація Pinecone, датасету та моделі...
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

Тестовий запит: "transformer attention mechanism for natural language processing"

================================================================================
1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК (top_k=5)
Запит: 'transformer attention mechanism for natural language processing'
================================================================================
1. [ID: 0704.3665] Score: 0.827912 | Year: 2007.0 | Cat: cs.CL
   Title:    On the Development of Text Input Method - Lessons Learned
   Abstract: Intelligent Input Methods (IM) are essential for making text entries in many
East Asian scripts, but their application to other languages has not been fully
explored. This paper discusses how such too...
2. [ID: 0706.0249] Score: 0.801572 | Year: 2007.0 | Cat: math.CO
   Title:    The Compositions of the Differential Operations and Gateaux Directional
  Derivative
   Abstract: In this paper we determine the number of the meaningful compositions of
higher order of the differential operations and Gateaux directional derivative....
3. [ID: 0704.3886] Score: 0.800088 | Year: 2007.0 | Cat: cs.AI
   Title:    A Note on Ontology and Ordinary Language
   Abstract: We argue for a compositional semantics grounded in a strongly typed ontology
that reflects our commonsense view of the world and the way we talk about it.
Assuming such a structure we show that the se...
4. [ID: 0704.3662] Score: 0.799774 | Year: 2007.0 | Cat: cs.HC
   Title:    An Automated Evaluation Metric for Chinese Text Entry
   Abstract: In this paper, we propose an automated evaluation metric for text entry. We
also consider possible improvements to existing text entry evaluation metrics,
such as the minimum string distance error rat...
5. [ID: 0704.2201] Score: 0.799686 | Year: 2007.0 | Cat: cs.CL
   Title:    Arabic Speech Recognition System using CMU-Sphinx4
   Abstract: In this paper we present the creation of an Arabic version of Automated
Speech Recognition System (ASR). This system is based on the open source
Sphinx-4, from the Carnegie Mellon University. Which is...

================================================================================
2A. ПОШУК ІЗ ФІЛЬТРАЦІЄЮ — Приклад A (year >= 2021 AND category == 'cs.LG')
================================================================================
Результатів не знайдено (порожній список).

================================================================================
2B. ПОШУК ІЗ ФІЛЬТРАЦІЄЮ — Приклад B (year < 2015, будь-яка категорія)
================================================================================
1. [ID: 0704.3665] Score: 0.827912 | Year: 2007.0 | Cat: cs.CL
   Title:    On the Development of Text Input Method - Lessons Learned
   Abstract: Intelligent Input Methods (IM) are essential for making text entries in many
East Asian scripts, but their application to other languages has not been fully
explored. This paper discusses how such too...
2. [ID: 0706.0249] Score: 0.801572 | Year: 2007.0 | Cat: math.CO
   Title:    The Compositions of the Differential Operations and Gateaux Directional
  Derivative
   Abstract: In this paper we determine the number of the meaningful compositions of
higher order of the differential operations and Gateaux directional derivative....
3. [ID: 0704.3886] Score: 0.800088 | Year: 2007.0 | Cat: cs.AI
   Title:    A Note on Ontology and Ordinary Language
   Abstract: We argue for a compositional semantics grounded in a strongly typed ontology
that reflects our commonsense view of the world and the way we talk about it.
Assuming such a structure we show that the se...
4. [ID: 0704.3662] Score: 0.799774 | Year: 2007.0 | Cat: cs.HC
   Title:    An Automated Evaluation Metric for Chinese Text Entry
   Abstract: In this paper, we propose an automated evaluation metric for text entry. We
also consider possible improvements to existing text entry evaluation metrics,
such as the minimum string distance error rat...
5. [ID: 0704.2201] Score: 0.799686 | Year: 2007.0 | Cat: cs.CL
   Title:    Arabic Speech Recognition System using CMU-Sphinx4
   Abstract: In this paper we present the creation of an Arabic version of Automated
Speech Recognition System (ASR). This system is based on the open source
Sphinx-4, from the Carnegie Mellon University. Which is...

================================================================================
3. ЛОКАЛЬНЕ ПОРІВНЯННЯ МЕТРИК (Cosine vs Dot Product vs L2-Distance)
================================================================================

--- COSINE SIMILARITY (більше = краще) ---
1. [ID: 0704.3665] Value: 0.827892 | Year: 2007 | Title: On the Development of Text Input Method - Lessons Learned...
2. [ID: 0706.0249] Value: 0.801654 | Year: 2007 | Title: The Compositions of the Differential Operations and Gateaux Directional
  D...
3. [ID: 0704.3886] Value: 0.800185 | Year: 2007 | Title: A Note on Ontology and Ordinary Language...
4. [ID: 0704.3662] Value: 0.799713 | Year: 2007 | Title: An Automated Evaluation Metric for Chinese Text Entry...
5. [ID: 0704.2201] Value: 0.799655 | Year: 2007 | Title: Arabic Speech Recognition System using CMU-Sphinx4...

--- DOT PRODUCT (більше = краще) ---
1. [ID: 0704.3665] Value: 0.827892 | Year: 2007 | Title: On the Development of Text Input Method - Lessons Learned...
2. [ID: 0706.0249] Value: 0.801654 | Year: 2007 | Title: The Compositions of the Differential Operations and Gateaux Directional
  D...
3. [ID: 0704.3886] Value: 0.800185 | Year: 2007 | Title: A Note on Ontology and Ordinary Language...
4. [ID: 0704.3662] Value: 0.799713 | Year: 2007 | Title: An Automated Evaluation Metric for Chinese Text Entry...
5. [ID: 0704.2201] Value: 0.799655 | Year: 2007 | Title: Arabic Speech Recognition System using CMU-Sphinx4...

--- L2-DISTANCE / EUCLIDEAN (менше = краще) ---
1. [ID: 0704.3665] Value: 0.586699 | Year: 2007 | Title: On the Development of Text Input Method - Lessons Learned...
2. [ID: 0706.0249] Value: 0.629834 | Year: 2007 | Title: The Compositions of the Differential Operations and Gateaux Directional
  D...
3. [ID: 0704.3886] Value: 0.632163 | Year: 2007 | Title: A Note on Ontology and Ordinary Language...
4. [ID: 0704.3662] Value: 0.632909 | Year: 2007 | Title: An Automated Evaluation Metric for Chinese Text Entry...
5. [ID: 0704.2201] Value: 0.633001 | Year: 2007 | Title: Arabic Speech Recognition System using CMU-Sphinx4...

Порядок топ-5 ідентичний для всіх трьох метрик: True
```

### Аналіз результатів пошуку

1. **Чистий семантичний пошук (`top_k=5`):**
   За запитом `"transformer attention mechanism for natural language processing"` модель знайшла статті 2007 року, тематично пов'язані з обробкою природної мови, семантикою та розпізнаванням мовлення: зокрема `0704.3665` (*On the Development of Text Input Method*, `cs.CL`, score `0.827912`), `0704.3886` (*A Note on Ontology and Ordinary Language*, `cs.AI`, score `0.800088`) та `0704.2201` (*Arabic Speech Recognition System using CMU-Sphinx4*, `cs.CL`, score `0.799686`). Оскільки архітектура Transformer з'явилася лише у 2017 році, у вибірці 2007 року семантичний пошук підібрав найближчі за змістом NLP-роботи того періоду.

2. **Порівняння фільтрації (Приклад A vs Приклад B):**
   * **Приклад A** (`year >= 2021` та `category == "cs.LG"`): повернув порожній список. Причина в тому, що підмножина `arxiv_subset.parquet` містить перші 10 000 записів архіву arXiv, які датовані переважно **2007 роком** — тож статей за останні 5 років у цій вибірці просто немає.
   * **Приклад B** (`year < 2015`, без обмеження за категорією): видав повністю ідентичний топ-5 до чистого семантичного пошуку (починаючи зі статті `0704.3665` зі скором `0.827912`), оскільки всі релевантні статті в нашій базі й так опубліковані до 2015 року, а зняття фільтра за категорією дозволило включити роботи з різних розділів (`cs.CL`, `math.CO`, `cs.AI`, `cs.HC`).

---

### Відповіді на обов’язкові теоретичні запитання

#### 1. Чи збігаються топ-5 для `cosine` і `dot product` і чому?
Так, топ-5 статей, їхній порядок і навіть точні значення скорів (наприклад, `0.827892` для `0704.3665` та `0.801654` для `0706.0249`) **повністю збігаються**.

Це пояснюється тим, що як документи в `02_embed.py`, так і вектор запиту були попередньо L2-нормалізовані (`normalize_embeddings=True`), тобто їхня евклідова довжина дорівнює одиниці ($\|\mathbf{a}\|_2 = 1$, $\|\mathbf{b}\|_2 = 1$). За цієї умови знаменник у формулі косинусної схожості дорівнює $1$, і косинусна схожість перетворюється на звичайний скалярний добуток:
$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} = \mathbf{a} \cdot \mathbf{b}$$

#### 2. Чи відрізняються результати для `L2` і чому?
Ні, порядок топ-5 результатів для евклідової відстані (`L2-distance`) **не відрізняється** від `cosine` і `dot product` (`Порядок топ-5 ідентичний для всіх трьох метрик: True`). Змінюється лише напрямок і шкала числових значень: замість максимізації схожості (`0.827892` → `0.799655`) ми бачимо мінімізацію відстані (`0.586699` → `0.633001`).

На одиничній гіперсфері ($\|\mathbf{a}\|_2 = \|\mathbf{b}\|_2 = 1$) евклідова відстань однозначно виражається через косинусну схожість:
$$\|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{\|\mathbf{a}\|_2^2 + \|\mathbf{b}\|_2^2 - 2(\mathbf{a} \cdot \mathbf{b})} = \sqrt{2(1 - \cos(\theta))}$$
Можна перевірити прямо на нашому першому результаті (`0704.3665`): $\sqrt{2 \cdot (1 - 0.827892)} = \sqrt{0.344216} \approx 0.586699$, що точно збігається з виводом скрипту. Оскільки $\sqrt{2(1 - \cos(\theta))}$ є строго спадною функцією від $\cos(\theta)$, найменша відстань завжди відповідає найбільшій косинусній схожості.

#### 3. Що сталося б, якби ембеддинги не були нормалізовані?
Якби ембеддинги не мали одиничної довжини ($\|\mathbf{v}\|_2 \neq 1$), результати цих метрик **розійшлися б**:
* **`cosine similarity`** продовжила б коректно ранжувати статті за семантикою, бо вона ділить скалярний добуток на норми векторів і враховує лише кут між ними.
* **`dot product`** почав би залежати від довжини векторів ($\|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos(\theta)$), через що документи з більшою магнітудою вектора отримували б завищений скор і витісняли б у топ більш релевантні за змістом статті.
* **`L2-distance`** реагувала б не лише на кут між векторами, а й на різницю їхніх норм ($\|\mathbf{a}\|_2^2 + \|\mathbf{b}\|_2^2$), через що семантично близькі статті з різною довжиною вектора опинялися б на великій евклідовій відстані від запиту.


# Частина 4 — Chunking

### Вивід виконання `scripts/05_chunking.py`

``` text
1. Відбір 30 найдовших анотацій із data/arxiv_subset.parquet...
   Довжина анотацій у вибірці: від 1835 до 1872 символів (середня: 1846.5).

2. Завантаження моделі allenai/specter2_base на 'cpu'...
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

3. Розбиття 30 найдовших анотацій двома стратегіями...
   Fixed-size chunking: створено 210 чанків (середня довжина: 320.2 символів).
   Semantic chunking:   створено 123 чанків (середня довжина: 449.6 символів).

4. Завантаження чанків у Pinecone...
   Створення індексу 'arxiv-chunks-fixed' (dim=768, metric=cosine)...
   Індекс 'arxiv-chunks-fixed' готовий.
Upsert -> arxiv-chunks-fixed: 100%|███████████████████████████████████████████████████████████████████████| 3/3 [00:03<00:00,  1.08s/it]
   Створення індексу 'arxiv-chunks-semantic' (dim=768, metric=cosine)...
   Індекс 'arxiv-chunks-semantic' готовий.
Upsert -> arxiv-chunks-semantic: 100%|████████████████████████████████████████████████████████████████████| 2/2 [00:08<00:00,  4.11s/it]

5. Очікування синхронізації індексів...
   Статистика 'arxiv-chunks-fixed':    {'dimension': 768,
 'index_fullness': 0.0,
 'namespaces': {'': {'vector_count': 210}},
 'total_vector_count': 210}
   Статистика 'arxiv-chunks-semantic': {'dimension': 768,
 'index_fullness': 0.0,
 'namespaces': {'': {'vector_count': 123}},
 'total_vector_count': 123}

6. Тестовий пошуковий запит по чанках:
   "theoretical analysis and mathematical properties of The SN 1987A Link to Gamma-Ray Bursts"

================================================================================
РЕЗУЛЬТАТИ ПОШУКУ В ІНДЕКСІ 'arxiv-chunks-fixed' (top_k=5)
================================================================================
1. [Chunk ID: 0706.1273_fixed_0] Score: 0.871845 | Paper: 0706.1273 (chunk #0.0)
   Title: Multicolor observations of the afterglow of the short/hard GRB 050724
   Text:  New information on short/hard gamma-ray bursts (GRBs) is being gathered
thanks to the discovery of their optical and X-ray afterglows. However, some
key aspects are still poorly understood, including the collimation level of the
outflow, the duration of the central engine activity, and the properties of the
progenitor systems. We want to constrain
2. [Chunk ID: 0706.1273_fixed_1] Score: 0.863810 | Paper: 0706.1273 (chunk #1.0)
   Title: Multicolor observations of the afterglow of the short/hard GRB 050724
   Text:  and the properties of the
progenitor systems. We want to constrain the physical properties of the short
GRB 050724 and of its host galaxy, and make some inferences on the global short
GRB population. We present optical observations of the afterglow of GRB 050724
and of its host galaxy, significantly expanding the existing dataset for this
event.
3. [Chunk ID: 0705.4061_fixed_3] Score: 0.853056 | Paper: 0705.4061 (chunk #3.0)
   Title: High energy afterglows and flares from Gamma-Ray Burst by Inverse
  Compton emission
   Text:  is expected both for a
short (standard ES) and a long (DES) duration central engine activity. In
particular, in the context of standard ES we are able to account for the
delayed emission observed in GRB940217. In the case of DES, we find that IC
scattering of X-ray flare photons can produce high energy flares in the GeV
band, which can be detected
4. [Chunk ID: 0705.4061_fixed_1] Score: 0.850512 | Paper: 0705.4061 (chunk #1.0)
   Title: High energy afterglows and flares from Gamma-Ray Burst by Inverse
  Compton emission
   Text:  the IC to synchrotron emission
ratio in the case of a short duration central engine. We then investigate the
case of ES by a long duration central engine, or delayed external shock (DES),
a model that can account for some of the flares observed in GRB X-ray light
curves. We present model predictions, in particular in terms of GeV vs
5. [Chunk ID: 0705.4061_fixed_2] Score: 0.843357 | Paper: 0705.4061 (chunk #2.0)
   Title: High energy afterglows and flares from Gamma-Ray Burst by Inverse
  Compton emission
   Text:  We present model predictions, in particular in terms of GeV vs X-ray
behavior, and compare them with other models proposed to explain the origin of
flares. We find that if most of the emission occurs when the fireball is in the
fast cooling regime, then a substantial GeV emission is expected both for a
short (standard ES) and a long (DES) duration

================================================================================
РЕЗУЛЬТАТИ ПОШУКУ В ІНДЕКСІ 'arxiv-chunks-semantic' (top_k=5)
================================================================================
1. [Chunk ID: 0706.1273_sem_0] Score: 0.875563 | Paper: 0706.1273 (chunk #0.0)
   Title: Multicolor observations of the afterglow of the short/hard GRB 050724
   Text:  New information on short/hard gamma-ray bursts (GRBs) is being gathered
thanks to the discovery of their optical and X-ray afterglows. However, some
key aspects are still poorly understood, including the collimation level of the
outflow, the duration of the central engine activity, and the properties of the
progenitor systems. We want to constrain the physical properties of the short
GRB 050724 and of its host galaxy, and make some inferences on the global short
GRB population.
2. [Chunk ID: 0705.4061_sem_1] Score: 0.845495 | Paper: 0705.4061 (chunk #1.0)
   Title: High energy afterglows and flares from Gamma-Ray Burst by Inverse
  Compton emission
   Text:  We present model predictions, in particular in terms of GeV vs X-ray
behavior, and compare them with other models proposed to explain the origin of
flares. We find that if most of the emission occurs when the fireball is in the
fast cooling regime, then a substantial GeV emission is expected both for a
short (standard ES) and a long (DES) duration central engine activity. In
particular, in the context of standard ES we are able to account for the
delayed emission observed in GRB940217.
3. [Chunk ID: 0706.1273_sem_3] Score: 0.842051 | Paper: 0706.1273 (chunk #3.0)
   Title: Multicolor observations of the afterglow of the short/hard GRB 050724
   Text:  GRB 050724 provides the most
compelling case for association between a short burst and a galaxy with old
stellar population. It thus plays a pivotal role in constraining progenitors
models, which should allow for long delays between birth and explosion.
4. [Chunk ID: 0706.0649_sem_0] Score: 0.833269 | Paper: 0706.0649 (chunk #0.0)
   Title: Spherically symmetric problem on the brane and galactic rotation curves
   Text:  We investigate the braneworld model with induced gravity to clarify the role
of the cross-over length scale \ell in the possible explanation of the
dark-matter phenomenon in astrophysics and in cosmology.
5. [Chunk ID: 0705.4061_sem_0] Score: 0.826979 | Paper: 0705.4061 (chunk #0.0)
   Title: High energy afterglows and flares from Gamma-Ray Burst by Inverse
  Compton emission
   Text:  We perform a detailed study of inverse Compton (IC) emission for a fireball
undergoing external shock (ES) in either a uniform or a wind-like interstellar
medium, and assess the relative importance of IC and synchrotron emissions. We
determine the primary model parameters driving the IC to synchrotron emission
ratio in the case of a short duration central engine. We then investigate the
case of ES by a long duration central engine, or delayed external shock (DES),
a model that can account for some of the flares observed in GRB X-ray light
curves.

```
## Частина 4 — Chunking (Порівняння стратегій розбиття)

### 1. Яка стратегія дає осмисленіші чанки та як це впливає на результати пошуку?

Однозначно осмисленіші та структурно цілісніші чанки формує **Semantic chunking** (семантичне розбиття). На відміну від **Fixed-size chunking**, який механічно ділить текст після досягнення заданого ліміту символів чи токенів, семантичний підхід оперує цілими реченнями та групує їх за змістовною близькістю (косинусною схожістю їхніх ембеддингів). У результаті кожен семантичний чанк відповідає завершеній мікротемі анотації — наприклад, окремо постановці задачі, опису запропонованого методу або результатам експериментів.

**Вплив на результати пошуку:**
* **Вища точність (Precision) та чистота скорів:** у семантичних чанках відсутній інформаційний «шум» від сусідніх тем, тому вектор чанка сфокусований на одній конкретній ідеї. Це дає вищі та більш контрастні значення `cosine similarity` для релевантних фрагментів.
* **Краща придатність для RAG-систем:** знайдений семантичний чанк можна одразу передавати у велику мовну модель (LLM) як контекст для відповіді без ризику втратити початок або кінець ключового твердження.
* **Компроміс за швидкістю та передбачуваністю:** `Semantic chunking` вимагає додаткових обчислень на етапі індексації (генерація ембеддингів для кожного речення окремо) і створює чанки нерівномірної довжини, тоді як `Fixed-size` працює миттєво та гарантує однаковий розмір векторних записів.

---

### 2. Що відбувається з якістю ембеддингу, якщо чанк розрізає речення навпіл?

Трансформерні моделі ембеддингів (зокрема `allenai/specter2_base`) використовують механізм самоуваги (*self-attention*), який будує векторне представлення всього фрагмента на основі синтаксичних і логічних зв’язків між словами в межах одного вікна. Коли речення розрізається посередині, виникають одразу кілька проблем:

1. **Втрата логічного зв’язку «суб’єкт — дія — результат»:** якщо в першому чанку залишилася умова (*«When applying L2 regularization to deep networks...»*), а висновок потрапив у наступний (*«...overfitting decreases by 15% on noisy datasets»*), жоден із двох чанків не містить повної думки.
2. **Спотворення змісту запереченнями та кванторами:** слова на кшталт *«however»*, *«unlike previous methods»*, *«not»* або *«only under the assumption that...»*, відірвані від основної частини речення, можуть змінити семантику фрагмента на протилежну.
3. **Усереднення вектора (Pooling Dilution):** через обірвані фрази на межах чанка механізм *mean pooling* усереднює неповноцінні контекстні токени, що «розмиває» результуючий вектор у 768-вимірному просторі та знижує його косинусну схожість із релевантним пошуковим запитом.

---

### 3. Як розмір `overlap` впливає на якість пошуку та кількість векторів у базі?

Параметр `overlap` (перекриття сусідніх чанків) слугує запобіжником від втрати контексту на стиках фрагментів при фіксованому розбитті, проте його вибір є балансом між якістю пошуку та витратами ресурсів:

* **Малий або нульовий `overlap` (0–5% від `chunk_size`):**
  * *Кількість векторів:* мінімальна (найменше витрат на індексацію, зберігання та RAM/storage у Pinecone).
  * *Якість пошуку:* високий ризик «сліпих зон» — якщо ключова фраза запиту припала точно на межу між двома чанками, вона розривається і жоден чанк не отримає високого скору.
* **Оптимальний `overlap` (10–20% від `chunk_size`, наприклад 50–70 символів при чанку 350 символів):**
  * *Кількість векторів:* зростає помірно (приблизно на 15–25%).
  * *Якість пошуку:* найкращий баланс — прикордонні речення або терміни повністю потрапляють хоча б в один із сусідніх чанків, що підвищує повноту пошуку (*Recall*) без критичного дублювання.
* **Надмірно великий `overlap` (40–50% і більше):**
  * *Кількість векторів:* різко зростає (майже вдвічі більше чанків на той самий обсяг тексту), що швидко вичерпує ліміти безкоштовного тарифу Pinecone та збільшує час пошуку.
  * *Якість пошуку:* у топ-`k` видачі починають з’являтися майже ідентичні дублікати сусідніх чанків з однієї й тієї самої статті, витісняючи інші релевантні документи та знижуючи різноманітність (*diversity*) результатів.


# Частина 5 — Гібридний пошук

### Вивід виконання `scripts/06_hybrid_search.py`

```text

1. Завантаження датасету та побудова локального індексу BM25...
   Індекс BM25 побудовано для 10000 документів.

2. Підключення до Pinecone та завантаження моделі SPECTER2...
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

3. Запуск порівняльного тестування на 3 запитах...

##########################################################################################
ЗАПИТ #1: "Markov Chain Monte Carlo Metropolis-Hastings sampling"
##########################################################################################

--- [1] BM25 (Лексичний пошук за ключовими словами) — Top-5 ---
1. [ID: 0704.3433] BM25: 31.6084 | Cat: cs.AI | Bayesian approach to rough set
2. [ID: 0705.0742] BM25: 30.3051 | Cat: cs.GL | MIMO detection employing Markov Chain Monte Carlo
3. [ID: 0704.0048] BM25: 28.7150 | Cat: gr-qc | Inference on white dwarf binary systems using the first round Mock LISA

4. [ID: 0704.1625] BM25: 23.5439 | Cat: math.PR | A Systematic Scan for 7-colourings of the Grid
5. [ID: 0704.1074] BM25: 22.4740 | Cat: math.ST | Markov basis and Groebner basis of Segre-Veronese configuration for
  te

--- [2] VECTOR SEARCH (Семантичний пошук Pinecone) — Top-5 ---
1. [ID: 0706.0118] CosSim: 0.8575 | Cat: q-bio.QM | DIA-MCIS. An Importance Sampling Network Randomizer for Network Motif
  
2. [ID: 0704.3433] CosSim: 0.8568 | Cat: cs.AI | Bayesian approach to rough set
3. [ID: 0704.1625] CosSim: 0.8366 | Cat: math.PR | A Systematic Scan for 7-colourings of the Grid
4. [ID: 0704.0062] CosSim: 0.8361 | Cat: cs.DS | On-line Viterbi Algorithm and Its Relationship to Random Walks
5. [ID: 0704.0464] CosSim: 0.8305 | Cat: q-bio.BM | Annealed importance sampling of dileucine peptide

--- [3] HYBRID SEARCH (Reciprocal Rank Fusion, k=60) — Top-5 ---
1. [ID: 0704.3433] RRF: 0.03252 (BM25 #1, Vec #2) | Cat: cs.AI | Bayesian approach to rough set
2. [ID: 0704.1625] RRF: 0.03150 (BM25 #4, Vec #3) | Cat: math.PR | A Systematic Scan for 7-colourings of the Grid
3. [ID: 0705.0742] RRF: 0.03128 (BM25 #2, Vec #6) | Cat: cs.GL | MIMO detection employing Markov Chain Monte Carlo
4. [ID: 0704.1074] RRF: 0.02967 (BM25 #5, Vec #10) | Cat: math.ST | Markov basis and Groebner basis of Segre-Veronese configurat
5. [ID: 0704.0048] RRF: 0.02869 (BM25 #3, Vec #18) | Cat: gr-qc | Inference on white dwarf binary systems using the first roun

##########################################################################################
ЗАПИТ #2: "methods for teaching computers to understand human language and meaning"
##########################################################################################

--- [1] BM25 (Лексичний пошук за ключовими словами) — Top-5 ---
1. [ID: 0706.1201] BM25: 28.1763 | Cat: cs.CY | Developing a Collaborative and Autonomous Training and Learning
  Enviro
2. [ID: 0705.3895] BM25: 26.6651 | Cat: q-bio.GN | Towards Understanding the Origin of Genetic Languages
3. [ID: 0705.1799] BM25: 24.9211 | Cat: math.GM | Subjective Questions and Answers for a Mathematics Instructor of Higher

4. [ID: 0706.0286] BM25: 24.3804 | Cat: physics.pop-ph | The social aspects of quantum entanglement
5. [ID: 0704.3780] BM25: 21.2146 | Cat: cs.NE | Stochastic Optimization Algorithms

--- [2] VECTOR SEARCH (Семантичний пошук Pinecone) — Top-5 ---
1. [ID: 0704.1319] CosSim: 0.8812 | Cat: physics.ed-ph | Using conceptual metaphor and functional grammar to explore how language
2. [ID: 0704.3665] CosSim: 0.8691 | Cat: cs.CL | On the Development of Text Input Method - Lessons Learned
3. [ID: 0705.0113] CosSim: 0.8473 | Cat: math.HO | The Mathematics
4. [ID: 0704.3182] CosSim: 0.8332 | Cat: nlin.CD | Python for Education: Computational Methods for Nonlinear Systems
5. [ID: 0706.1127] CosSim: 0.8321 | Cat: cs.CY | Redesigning Computer-based Learning Environments: Evaluation as
  Commun

--- [3] HYBRID SEARCH (Reciprocal Rank Fusion, k=60) — Top-5 ---
1. [ID: 0704.3665] RRF: 0.02895 (BM25 #18, Vec #2) | Cat: cs.CL | On the Development of Text Input Method - Lessons Learned
2. [ID: 0705.1799] RRF: 0.02837 (BM25 #3, Vec #20) | Cat: math.GM | Subjective Questions and Answers for a Mathematics Instructo
3. [ID: 0706.0286] RRF: 0.02739 (BM25 #4, Vec #25) | Cat: physics.pop-ph | The social aspects of quantum entanglement
4. [ID: 0704.1854] RRF: 0.02721 (BM25 #13, Vec #14) | Cat: physics.ed-ph | Teaching for transfer
5. [ID: 0706.1066] RRF: 0.02706 (BM25 #24, Vec #6) | Cat: cs.CY | Applying Test-Paradigms in a Generic Tutoring System Concept

##########################################################################################
ЗАПИТ #3: "Support Vector Machine kernel classification for gene expression"
##########################################################################################

--- [1] BM25 (Лексичний пошук за ключовими словами) — Top-5 ---
1. [ID: 0705.0210] BM25: 29.0830 | Cat: math.ST | Un r\'esultat de consistance pour des SVM fonctionnels par interpolation
2. [ID: 0705.0209] BM25: 25.1117 | Cat: math.ST | Support vector machine for functional data classification
3. [ID: 0704.3453] BM25: 23.8700 | Cat: cs.AI | An Adaptive Strategy for the Classification of G-Protein Coupled
  Recep
4. [ID: 0705.0197] BM25: 19.4796 | Cat: cs.AI | Fault Classification in Cylinders Using Multilayer Perceptrons, Support

5. [ID: 0705.2604] BM25: 18.0441 | Cat: cs.CE | Computational Intelligence for Condition Monitoring

--- [2] VECTOR SEARCH (Семантичний пошук Pinecone) — Top-5 ---
1. [ID: 0705.0209] CosSim: 0.8690 | Cat: math.ST | Support vector machine for functional data classification
2. [ID: 0705.0210] CosSim: 0.8531 | Cat: math.ST | Un r\'esultat de consistance pour des SVM fonctionnels par interpolation
3. [ID: 0705.2604] CosSim: 0.8420 | Cat: cs.CE | Computational Intelligence for Condition Monitoring
4. [ID: 0704.0611] CosSim: 0.8397 | Cat: physics.comp-ph | Modeling the field of laser welding melt pool by RBFNN
5. [ID: 0704.1028] CosSim: 0.8388 | Cat: cs.LG | A neural network approach to ordinal regression

--- [3] HYBRID SEARCH (Reciprocal Rank Fusion, k=60) — Top-5 ---
1. [ID: 0705.0210] RRF: 0.03252 (BM25 #1, Vec #2) | Cat: math.ST | Un r\'esultat de consistance pour des SVM fonctionnels par i
2. [ID: 0705.0209] RRF: 0.03252 (BM25 #2, Vec #1) | Cat: math.ST | Support vector machine for functional data classification
3. [ID: 0705.2604] RRF: 0.03126 (BM25 #5, Vec #3) | Cat: cs.CE | Computational Intelligence for Condition Monitoring
4. [ID: 0705.0197] RRF: 0.03078 (BM25 #4, Vec #6) | Cat: cs.AI | Fault Classification in Cylinders Using Multilayer Perceptro
5. [ID: 0704.1028] RRF: 0.03054 (BM25 #6, Vec #5) | Cat: cs.LG | A neural network approach to ordinal regression

```

## Частина 5 — Гібридний пошук (BM25 + Vector Search через RRF)

### Порівняльна таблиця методів пошуку (3 запити × 3 методи)

| Запит | BM25 (Топ-1 / Топ-3) | Vector Search (Топ-1 / Топ-3) | Hybrid Search — RRF (Топ-1 / Топ-3) |
| :--- | :--- | :--- | :--- |
| **1. Точні терміни:**<br>`"Markov Chain Monte Carlo Metropolis-Hastings sampling"` | **1.** `0704.3433` (*Bayesian approach to rough set*, `31.61`)<br>**2.** `0705.0742` (*MIMO detection employing Markov Chain Monte Carlo*, `30.31`)<br>**3.** `0704.0048` (*Inference on white dwarf binary systems...*, `28.72`) | **1.** `0706.0118` (*DIA-MCIS. An Importance Sampling Network Randomizer...*, `0.8575`)<br>**2.** `0704.3433` (*Bayesian approach to rough set*, `0.8568`)<br>**3.** `0704.1625` (*A Systematic Scan for 7-colourings of the Grid*, `0.8366`) | **1.** `0704.3433` (`RRF: 0.03252`, BM25 #1 + Vec #2)<br>**2.** `0704.1625` (`RRF: 0.03150`, BM25 #4 + Vec #3)<br>**3.** `0705.0742` (`RRF: 0.03128`, BM25 #2 + Vec #6) |
| **2. Описове перефразування:**<br>`"methods for teaching computers to understand human language and meaning"` | **1.** `0706.1201` (*Developing a Collaborative and Autonomous Training...*, `28.18`)<br>**2.** `0705.3895` (*Towards Understanding the Origin of Genetic Languages*, `26.67`)<br>**3.** `0705.1799` (*Subjective Questions and Answers for a Mathematics Instructor...*, `24.92`) | **1.** `0704.1319` (*Using conceptual metaphor and functional grammar...*, `0.8812`)<br>**2.** `0704.3665` (*On the Development of Text Input Method...*, `0.8691`)<br>**3.** `0705.0113` (*The Mathematics*, `0.8473`) | **1.** `0704.3665` (`RRF: 0.02895`, BM25 #18 + Vec #2)<br>**2.** `0705.1799` (`RRF: 0.02837`, BM25 #3 + Vec #20)<br>**3.** `0706.0286` (`RRF: 0.02739`, BM25 #4 + Vec #25) |
| **3. Змішаний науковий запит:**<br>`"Support Vector Machine kernel classification for gene expression"` | **1.** `0705.0210` (*Un résultat de consistance pour des SVM fonctionnels...*, `29.08`)<br>**2.** `0705.0209` (*Support vector machine for functional data classification*, `25.11`)<br>**3.** `0704.3453` (*An Adaptive Strategy for the Classification of GPCR...*, `23.87`) | **1.** `0705.0209` (*Support vector machine for functional data classification*, `0.8690`)<br>**2.** `0705.0210` (*Un résultat de consistance pour des SVM fonctionnels...*, `0.8531`)<br>**3.** `0705.2604` (*Computational Intelligence for Condition Monitoring*, `0.8420`) | **1.** `0705.0210` (`RRF: 0.03252`, BM25 #1 + Vec #2)<br>**2.** `0705.0209` (`RRF: 0.03252`, BM25 #2 + Vec #1)<br>**3.** `0705.2604` (`RRF: 0.03126`, BM25 #5 + Vec #3) |

---

### Відповіді на запитання Частини 5

#### 1. Який метод дав кращий результат і чому?
Найбільш збалансовані та стабільні результати на всіх трьох типах запитів показав **Hybrid Search (RRF)**, оскільки він компенсує слабкі місця кожного окремого підходу:
* **На Запиті #1 (специфічні терміни MCMC):** `BM25` чудово впіймав точні збіги слів (`0705.0742` про MCMC на 2-му місці), тоді як `Vector Search` трохи розмив увагу на загальні методи семплінгу (`Importance Sampling`). Гібридний пошук вивів на 1-ше місце статтю `0704.3433` (яка була №1 у BM25 і №2 у Vector Search) та втримав у топ-3 спеціалізовану MCMC-роботу `0705.0742`.
* **На Запиті #2 (описовий запит без точних термінів NLP):** `BM25` спрацював слабо, бо зачепився за окремі слова *«Languages»* та *«Teaching»* і видав нерелевантні статті з генетики (`0705.3895`) та квантової фізики (`0706.0286`). Натомість `Vector Search` розпізнав семантику обробки мови (`0704.3665`, `cs.CL`), і завдяки цьому в `Hybrid Search` саме релевантна NLP-стаття `0704.3665` посіла 1-ше місце (`RRF: 0.02895`).
* **На Запиті #3 (змішаний запит про SVM і класифікацію):** обидва методи впевнено знайшли ключові роботи по SVM (`0705.0210` та `0705.0209`), а RRF об’єднав їхні сигнали, присудивши обом лідерам однаковий максимальний RRF-скор (`0.03252`) і підтягнувши на 4-те та 5-те місця статті `0705.0197` (класифікація за допомогою SVM) та `0704.1028` (`cs.LG`).

#### 2. Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів, і чому?
Так, і наші експерименти це наочно підтвердили, особливо на **Запиті #2**:
* У топ-5 гібридного пошуку на **4-му** та **5-му** місцях з'явилися статті **`0704.1854`** (*Teaching for transfer*, `RRF: 0.02721`) та **`0706.1066`** (*Applying Test-Paradigms in a Generic Tutoring System Concept*, `RRF: 0.02706`), яких **не було в топ-5 жодного окремого методу**.
* **Чому так сталося:** стаття `0704.1854` посіла 13-те місце у `BM25` і 14-те у `Vector Search` (а `0706.1066` — 24-те у `BM25` і 6-те у `Vector Search`). Оскільки обидва ретривери стабільно вважали ці документи помірно релевантними (вони потрапили в топ-25 кандидатів обох списків), їхні RRF-внески просумувалися ($\frac{1}{60+13} + \frac{1}{60+14} \approx 0.02721$), що виявилося вищим за скор документа, який був, наприклад, на 1-му місці лише в одному списку, але повністю відсутній у топ-25 іншого ($\frac{1}{60+1} + 0 \approx 0.01639$). Таким чином, RRF винагороджує **консенсус** між двома моделями.

#### 3. Як зміна параметра $k$ в RRF впливає на видачу (наприклад, $k=60$ vs $k=1$)?
У формулі $\text{RRF}(d) = \sum \frac{1}{k + \text{rank}(d)}$ константа $k$ виконує роль **параметра згладжування**, який регулює, наскільки сильно перші позиції переважають над рештою списку:
* **При малому $k$ (наприклад, $k=1$):** різниця між 1-м, 2-м і 5-м місцями є величезною:
  * 1-ше місце дає $\frac{1}{1+1} = 0.500$,
  * 2-ге місце дає $\frac{1}{1+2} = 0.333$,
  * 10-те місце дає лише $\frac{1}{1+10} = 0.091$.
  У результаті домінують документи, які посіли топ-1 або топ-2 хоча б в одному з ретриверів (наприклад, у Запиті #2 випадковий збіг BM25 `0706.1201` з 1-го місця отримав би $0.500$ і гарантовано витіснив би консенсусні документи з 13–14 місць). Видача стає «жорсткою» і чутливою до викидів одного ретривера.
* **При стандартному $k=60$:** крива штрафів за позицію стає пологою ($\frac{1}{61} \approx 0.01639$ для 1-го місця проти $\frac{1}{70} \approx 0.01429$ для 10-го місця — різниця всього ~13%). Це не дає одному ретриверу монополізувати видачу і дозволяє документам, які знайшли **обидва** методи одночасно навіть на 6–15 позиціях, обійти одиночних лідерів.


## Частина 6 — Аналіз і висновки

### 1. Коли семантичний пошук виграє у пошуку за ключовими словами, а коли — програє?

**Де виграє семантичний пошук (Dense Vector Search):**
* **Синоніми, перефразування та концептуальні запити:** коли користувач описує суть проблеми іншими словами (наприклад, *"methods for teaching computers to understand human language and meaning"* замість точного терміна *"Natural Language Processing"*). Модель ембеддингів відображає семантично близькі фрази в сусідні точки 768-вимірного простору, тоді як лексичний пошук (BM25) не знаходить збігів за словами.
* **Міждисциплінарні та багатозначні запити:** нейромережа враховує контекст усього речення і відрізняє *«kernel»* у машинному навчанні (SVM) від *«kernel»* в операційних системах.
* **Нечіткі запити та природна мова:** семантичний пошук добре працює з довгими запитами у формі запитань або описів задач без необхідності підбирати точні ключові слова.

**Де виграє пошук за ключовими словами (BM25 / Sparse Search):**
* **Точні терміни, абревіатури, коди та власні назви:** коли користувач шукає конкретну назву алгоритму, моделі, хімічної формули, номера стандарту чи рідкісного терміна (наприклад, *"Metropolis-Hastings"*, *"CMU-Sphinx4"*, *"GPT-4o"*). Для трансформера рідкісна абревіатура може розбиватися на неінформативні підтокени, тоді як BM25 миттєво надає таким унікальним словам високу вагу (IDF).
* **Out-of-Domain (нові або вузькоспеціалізовані домени):** якщо в науці чи індустрії з'явився новий термін, якого не було в навчальній вибірці моделі ембеддингів, векторна модель не знатиме його семантики, а пошук за ключовими словами безпомилково знайде всі згадки.

**Висновок:** найкращою практикою в продакшн-системах є **гібридний пошук** (поєднання BM25 та векторного пошуку через RRF), який об'єднує точність лексичного збігу та гнучкість семантичного розуміння.

---

### 2. Як розмір чанка впливає на точність і повноту (Precision vs Recall) пошуку?

Вибір розміру чанка безпосередньо визначає компроміс між **точністю (`Precision`)** та **повнотою (`Recall`)**:

* **Малі чанки (наприклад, 1–2 речення або 150–300 символів):**
  * **Високий `Precision`:** вектор такого чанка концентрується на одній конкретній думці чи факті, без «розмивання» іншими темами. Якщо запит стосується вузької деталі, релевантний малий чанк отримає дуже високий скор.
  * **Нижчий `Recall` та втрата контексту:** окреме речення часто не містить загального контексту статті (наприклад, про який саме датасет або об’єкт дослідження йдеться в попередньому абзаці), тому система може пропустити релевантний фрагмент, якщо ключові слова контексту залишилися в сусідньому чанку.
* **Великі чанки (наприклад, 1000–2000+ символів або ціла анотація/розділ):**
  * **Вищий `Recall` для широких тем:** чанк містить багато пов’язаних ідей та контексту, тому легше охоплює складні багатоаспектні запити.
  * **Нижчий `Precision` (ефект усереднення / Pooling Dilution):** модель змушена стиснути кілька різних думок в один вектор фіксованої розмірності (768 чисел). Через це важливі дрібні факти «губляться» в усередненому представленні, знижуючи точність пошуку конкретних деталей.

---

### 3. Математичний зв’язок між `L2-distance` та `cosine similarity` для нормалізованих векторів

Нехай $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$ — два вектори ембеддингів. За визначенням евклідової відстані (L2-норми різниці векторів), квадрат відстані між ними дорівнює скалярному добутку різниці векторів самої на себе:

$$\|\mathbf{a} - \mathbf{b}\|_2^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b}) = \|\mathbf{a}\|_2^2 + \|\mathbf{b}\|_2^2 - 2(\mathbf{a} \cdot \mathbf{b})$$

З іншого боку, скалярний добуток пов’язаний із косинусною схожістю через довжини векторів:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2 \, \cos(\theta)$$

Якщо обидва вектори попередньо пройшли L2-нормалізацію (`normalize_embeddings=True`), їхні норми дорівнюють одиниці:

$$\|\mathbf{a}\|_2 = 1, \quad \|\mathbf{b}\|_2 = 1$$

Підставляючи ці значення у вираз для квадрата евклідової відстані, отримуємо точну аналітичну залежність:

$$\|\mathbf{a} - \mathbf{b}\|_2^2 = 1^2 + 1^2 - 2 \cdot 1 \cdot 1 \cdot \cos(\theta) = 2 - 2\cos(\theta) = 2\big(1 - \cos(\theta)\big)$$

Звідси власне евклідова відстань між одиничними векторами дорівнює:

$$\|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{2\big(1 - \cos(\theta)\big)}$$

Оскільки $\cos(\theta) \in [-1, 1]$, на одиничній гіперсфері L2-відстань змінюється в межах $[0, 2]$ (де $0$ відповідає ідентичним векторам при $\cos(\theta) = 1$, а $2$ — протилежним при $\cos(\theta) = -1$) і є строго монотонно спадною функцією від косинусної схожості.

---

### 4. Обмеження безкоштовного тарифу Pinecone (Starter)

Під час виконання лабораторної роботи на плані **Pinecone Starter** виявлено та враховано такі ключові обмеження:
1. **Ліміт на кількість індексів:** дозволено мати не більше **5 serverless-індексів** одночасно в межах одного проєкту (у роботі використано 3 індекси: `arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic`).
2. **Ліміт на обсяг сховища (Storage):** безкоштовний план надає до **2 ГБ** дискового простору для векторів та метаданих (при розмірності 768 `float32` один вектор займає ~3 КБ без урахування індексних структур і метаданих, що дозволяє зберігати орієнтовно до 300–500 тис. записів із компактними метаданими).
3. **Обмеження пропускної здатності (Read/Write Units):** лімітована кількість операцій читання (RU) та запису (WU) на місяць, що вимагає батчевого завантаження (`batch_size=100`) замість поодиноких запитів `upsert`.
4. **Обмеження розміру метаданих:** до **40 КБ** на один вектор і відсутність підтримки складних вкладених JSON-об'єктів у фільтрах (саме тому в скрипті `03_load_to_pinecone.py` ми зберігали лише обрізане прев'ю `abstract_preview[:500]`, а повні тексти отримували з локального Parquet-файлу).
5. **Обмежена географія розгортання:** serverless-індекси на безкоштовному плані доступні лише в базовому регіоні (`aws` / `us-east-1`) без мультирегіональної реплікації та гарантованого SLA.

---

### 5. Як змінити архітектуру при масштабуванні з 10 000 до 10 000 000 статей?

Перехід у 1000 разів (від $10^4$ до $10^7$ документів, а з урахуванням чанкінгу — до $5 \cdot 10^7$ векторів) вимагає комплексної перебудови кожного рівня системи:

1. **Етап генерації ембеддингів (Compute & Pipeline):**
   * Замість послідовного запуску на одному CPU/GPU використати **розподілену обробку на кластері GPU** (наприклад, Ray Data, Spark або Kubernetes Jobs із батчами `batch_size=256–512` у форматі `FP16`/`BF16`), що скоротить час векторизації з десятків годин до кількох хвилин.
   * Зберігати проміжні ембеддинги не в одному монолітному `.npy`-файлі (який для 10 млн × 768 `float32` важитиме ~30 ГБ і не поміститься в RAM звичайної машини), а у **партиціонованих Parquet-файлах** або memory-mapped масивах (`np.memmap`).
2. **Стиснення векторів (Quantization):**
   * Для економії оперативної пам’яті та вартості індексу застосувати **квантизацію векторів** — Scalar Quantization (`SQ8`, зменшення розміру в 4 рази з втратою точності менше ніж 1%) або Product Quantization (`PQ`) / Binary Quantization з подальшим переранжуванням (rescoring) топ-100 кандидатів у повній точності `float32`.
3. **Архітектура векторної бази даних і зберігання метаданих:**
   * Перейти на платний **Production-тариф Pinecone** (або self-hosted кластер **Qdrant** із шардуванням та реплікацією для високої доступності та низької затримки).
   * Використовувати **Namespaces** або партиціонування індексів за роками чи великими галузями (`cs`, `physics`, `math`), щоб звужувати простір пошуку ще до обходу ANN-графа.
   * Повні тексти анотацій і великі метадані винести в окреме швидке сховище (наприклад, **PostgreSQL**, **MongoDB** або **S3 + DynamoDB**), залишаючи у векторній БД лише ID та поля, за якими реально виконується префільтрація (`year`, `category`).
4. **Масштабування гібридного пошуку та ранжування:**
   * Локальний in-memory `BM25Okapi` не витримає 10 млн документів у RAM — його потрібно замінити на розподілений пошуковий рушій (**Elasticsearch / OpenSearch**) або використовувати **Sparse Vectors у Pinecone** (наприклад, SPLADE).
   * Додати **двоетапний пайплайн пошуку (Retrieve & Rerank)**: на першому етапі швидко відбирати топ-100 кандидатів гібридним пошуком (ANN + BM25), а на другому — пропускати їх через легкий **Cross-Encoder Reranker** (наприклад, `BAAI/bge-reranker-large`) для максимальної точності фінального топ-10.