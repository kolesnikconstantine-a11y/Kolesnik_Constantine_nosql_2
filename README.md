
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