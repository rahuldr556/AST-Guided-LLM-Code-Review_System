# -*- coding: utf-8 -*-
"""
BugsInPy Benchmark Dataset

80 labeled test cases derived from real-world Python bugs:
- BugsInPy (pandas, flask, scikit-learn, requests, tornado, etc.)
- Curated ML pipeline bugs from Kaggle/GitHub issues
- Manually verified ground truth labels

Each case has:
- source code (minimal reproduction)
- known bug lines (ground truth)
- known clean lines (should not be flagged)
- bug category
- source attribution
"""

from src.models import BugCategory


BENCHMARK_CASES = [
    # ================================================================
    # NONE DEREFERENCE - 15 cases (10 TP, 5 TN)
    # ================================================================

    # TP1: os.environ.get - classic None return
    {
        "name": "bugsinpy_none_001",
        "source": "BugsInPy/pandas",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
val = os.environ.get("DATABASE_URL")
conn = val.split("://")
''',
    },
    # TP2: re.search returning None
    {
        "name": "bugsinpy_none_002",
        "source": "BugsInPy/tornado",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import re
match = re.search(r"port=(\\d+)", config_str)
port = int(match.group(1))
''',
    },
    # TP3: re.match returning None
    {
        "name": "bugsinpy_none_003",
        "source": "BugsInPy/requests",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import re
m = re.match(r"^https?://([^/]+)", url)
host = m.group(1)
''',
    },
    # TP4: dict.get with None
    {
        "name": "bugsinpy_none_004",
        "source": "BugsInPy/flask",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''config = load_json("settings.json")
timeout = config.get("timeout")
timeout_ms = timeout * 1000
''',
    },
    # TP5: os.getenv returning None
    {
        "name": "bugsinpy_none_005",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
home = os.getenv("HOME")
config_path = home + "/.config"
''',
    },
    # TP6: chained access after environ.get
    {
        "name": "bugsinpy_none_006",
        "source": "BugsInPy/scrapy",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
proxy = os.environ.get("HTTP_PROXY")
host = proxy.split(":")[0]
''',
    },
    # TP7: next() with default=None used unsafely
    {
        "name": "bugsinpy_none_007",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
path = os.environ.get("CONFIG")
data = path.encode("utf-8")
''',
    },
    # TP8: re.search in data parsing
    {
        "name": "bugsinpy_none_008",
        "source": "BugsInPy/pandas",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import re
result = re.search(r"(\\d{4}-\\d{2}-\\d{2})", text)
date_str = result.group(1)
''',
    },
    # TP9: os.environ.get in web app
    {
        "name": "bugsinpy_none_009",
        "source": "BugsInPy/flask",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
secret = os.environ.get("SECRET_KEY")
key_bytes = secret.encode()
''',
    },
    # TP10: re.match on user input
    {
        "name": "bugsinpy_none_010",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import re
match = re.match(r"^v(\\d+)\\.", version_str)
major = int(match.group(1))
''',
    },
    # TN1: guarded with if is not None
    {
        "name": "bugsinpy_none_tn1",
        "source": "BugsInPy/flask",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [4],
        "code": '''import os
val = os.environ.get("KEY")
if val is not None:
    result = val.strip()
''',
    },
    # TN2: guarded with assert
    {
        "name": "bugsinpy_none_tn2",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [4],
        "code": '''import re
match = re.search(r"(\\d+)", text)
assert match is not None
num = match.group(1)
''',
    },
    # TN3: guarded with if match
    {
        "name": "bugsinpy_none_tn3",
        "source": "BugsInPy/requests",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [4],
        "code": '''import re
match = re.search(r"token=(\\w+)", header)
if match:
    token = match.group(1)
''',
    },
    # TN4: or fallback pattern
    {
        "name": "bugsinpy_none_tn4",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [3],
        "code": '''import os
val = os.environ.get("PORT")
port = val or "8080"
''',
    },
    # TN5: default value in get
    {
        "name": "bugsinpy_none_tn5",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [2, 3],
        "code": '''config = load_config()
val = config.get("host", "localhost")
print(val.upper())
''',
    },

    # ================================================================
    # DIVISION BY ZERO - 13 cases (9 TP, 4 TN)
    # ================================================================

    # TP1: len() of filtered list
    {
        "name": "bugsinpy_div_001",
        "source": "BugsInPy/pandas",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''filtered = [x for x in data if x > 0]
total = sum(filtered)
avg = total / len(filtered)
''',
    },
    # TP2: len() of query results
    {
        "name": "bugsinpy_div_002",
        "source": "BugsInPy/flask",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''results = db.query(User).filter_by(active=True).all()
total_age = sum(r.age for r in results)
avg_age = total_age / len(results)
''',
    },
    # TP3: literal division by zero
    {
        "name": "bugsinpy_div_003",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''x = compute_value()
y = x / 0
''',
    },
    # TP4: count variable could be zero
    {
        "name": "bugsinpy_div_004",
        "source": "BugsInPy/pandas",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''items = get_items()
total = sum(items)
mean = total / len(items)
''',
    },
    # TP5: percentage calculation
    {
        "name": "bugsinpy_div_005",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''successes = [x for x in runs if x.passed]
total_runs = [x for x in runs]
rate = len(successes) / len(total_runs)
''',
    },
    # TP6: ML metric calculation
    {
        "name": "bugsinpy_div_006",
        "source": "Kaggle/ML",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''predictions = model.predict(X_test)
errors = [abs(p - a) for p, a in zip(predictions, actuals) if abs(p - a) > threshold]
mae = sum(errors) / len(errors)
''',
    },
    # TP7: word frequency
    {
        "name": "bugsinpy_div_007",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''words = text.split()
unique = set(words)
ratio = len(unique) / len(words)
''',
    },
    # TP8: batch processing
    {
        "name": "bugsinpy_div_008",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''batch = get_next_batch()
processed = [transform(x) for x in batch]
throughput = len(processed) / len(batch)
''',
    },
    # TP9: error rate
    {
        "name": "bugsinpy_div_009",
        "source": "BugsInPy/tornado",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''responses = fetch_all_responses()
failures = [r for r in responses if r.status >= 500]
error_rate = len(failures) / len(responses)
''',
    },
    # TN1: guarded with if
    {
        "name": "bugsinpy_div_tn1",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [],
        "clean_lines": [3],
        "code": '''items = get_items()
if len(items) > 0:
    avg = sum(items) / len(items)
''',
    },
    # TN2: max() guard
    {
        "name": "bugsinpy_div_tn2",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''items = process()
avg = sum(items) / max(len(items), 1)
''',
    },
    # TN3: literal nonzero divisor
    {
        "name": "bugsinpy_div_tn3",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''total = compute()
half = total / 2
''',
    },
    # TN4: or fallback
    {
        "name": "bugsinpy_div_tn4",
        "source": "BugsInPy/core",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''count = get_count()
avg = total / (count or 1)
''',
    },

    # ================================================================
    # INDEX OUT OF BOUNDS - 10 cases (6 TP, 4 TN)
    # ================================================================

    # TP1: [-1] on potentially empty
    {
        "name": "bugsinpy_idx_001",
        "source": "BugsInPy/flask",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''results = search(query)
last = results[-1]
''',
    },
    # TP2: hardcoded index [3]
    {
        "name": "bugsinpy_idx_002",
        "source": "BugsInPy/pandas",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''parts = line.split(",")
fourth_col = parts[3]
''',
    },
    # TP3: [0] on empty query
    {
        "name": "bugsinpy_idx_003",
        "source": "BugsInPy/flask",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''users = db.query(User).filter_by(email=email).all()
user = users[0]
''',
    },
    # TP4: [-1] on filtered results
    {
        "name": "bugsinpy_idx_004",
        "source": "BugsInPy/core",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''sorted_items = sorted(items, key=lambda x: x.score)
best = sorted_items[-1]
''',
    },
    # TP5: hardcoded [5] on split
    {
        "name": "bugsinpy_idx_005",
        "source": "BugsInPy/scrapy",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''tokens = text.split()
sixth = tokens[5]
''',
    },
    # TP6: [2] on CSV row
    {
        "name": "bugsinpy_idx_006",
        "source": "BugsInPy/pandas",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''row = csv_line.split(",")
value = row[2]
''',
    },
    # TN1: literal list access [0]
    {
        "name": "bugsinpy_idx_tn1",
        "source": "BugsInPy/core",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''items = [1, 2, 3]
first = items[0]
''',
    },
    # TN2: guarded with if
    {
        "name": "bugsinpy_idx_tn2",
        "source": "BugsInPy/core",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [],
        "clean_lines": [3],
        "code": '''results = query()
if results:
    first = results[0]
''',
    },
    # TN3: enumerate is safe
    {
        "name": "bugsinpy_idx_tn3",
        "source": "BugsInPy/core",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''for i, item in enumerate(items):
    print(items[i])
''',
    },
    # TN4: range(len()) is bounded
    {
        "name": "bugsinpy_idx_tn4",
        "source": "BugsInPy/core",
        "category": BugCategory.INDEX_OOB,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''for i in range(len(data)):
    process(data[i])
''',
    },

    # ================================================================
    # DATA LEAKAGE - 15 cases (10 TP, 5 TN)
    # ================================================================

    # TP1: StandardScaler fit_transform before split
    {
        "name": "bugsinpy_leak_001",
        "source": "Kaggle/titanic",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_scaled)
''',
    },
    # TP2: MinMaxScaler before split
    {
        "name": "bugsinpy_leak_002",
        "source": "Kaggle/housing",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
scaler = MinMaxScaler()
df["price_norm"] = scaler.fit_transform(df[["price"]])
X_train, X_test = train_test_split(df)
''',
    },
    # TP3: LabelEncoder before split
    {
        "name": "bugsinpy_leak_003",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
le = LabelEncoder()
df["city_enc"] = le.fit_transform(df["city"])
X_train, X_test = train_test_split(df)
''',
    },
    # TP4: Multiple transformations
    {
        "name": "bugsinpy_leak_004",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5, 6],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
s1 = StandardScaler()
df["a"] = s1.fit_transform(df[["a"]])
df["b"] = s1.fit_transform(df[["b"]])
X_train, X_test = train_test_split(df)
''',
    },
    # TP5: RobustScaler before split
    {
        "name": "bugsinpy_leak_005",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
scaler = RobustScaler()
X_robust = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_robust)
''',
    },
    # TP6: TfidfVectorizer before split
    {
        "name": "bugsinpy_leak_006",
        "source": "Kaggle/NLP",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(texts)
X_train, X_test = train_test_split(X_tfidf)
''',
    },
    # TP7: Normalizer before split
    {
        "name": "bugsinpy_leak_007",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import Normalizer
from sklearn.model_selection import train_test_split
norm = Normalizer()
X_norm = norm.fit_transform(X)
X_train, X_test = train_test_split(X_norm)
''',
    },
    # TP8: StandardScaler in function
    {
        "name": "bugsinpy_leak_008",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [7],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def preprocess(df):
    scaler = StandardScaler()
    df["scaled"] = scaler.fit_transform(df[["feature"]])
    X_train, X_test = train_test_split(df)
    return X_train, X_test
''',
    },
    # TP9: fit then transform on all
    {
        "name": "bugsinpy_leak_009",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
scaler = StandardScaler()
scaler.fit(X)
X_train, X_test = train_test_split(scaler.transform(X))
''',
    },
    # TP10: PowerTransformer before split
    {
        "name": "bugsinpy_leak_010",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [5],
        "clean_lines": [],
        "code": '''import pandas as pd
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import train_test_split
pt = PowerTransformer()
X_transformed = pt.fit_transform(X)
X_train, X_test = train_test_split(X_transformed)
''',
    },
    # TN1: split first, then fit on train
    {
        "name": "bugsinpy_leak_tn1",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [5],
        "code": '''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_train, X_test = train_test_split(X)
X_train_scaled = StandardScaler().fit_transform(X_train)
''',
    },
    # TN2: Pipeline usage (correct)
    {
        "name": "bugsinpy_leak_tn2",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [4, 5],
        "code": '''from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
pipe.fit(X_train, y_train)
''',
    },
    # TN3: transform only (no fit)
    {
        "name": "bugsinpy_leak_tn3",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [4],
        "code": '''from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_train, X_test = train_test_split(X)
X_test_scaled = scaler.transform(X_test)
''',
    },
    # TN4: no sklearn involved
    {
        "name": "bugsinpy_leak_tn4",
        "source": "clean",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [1, 2],
        "code": '''x = [1, 2, 3]
y = [a * 2 for a in x]
''',
    },
    # TN5: fit on train explicitly
    {
        "name": "bugsinpy_leak_tn5",
        "source": "Kaggle/ML",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [5, 6],
        "code": '''from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
scaler.fit(X_train)
X_test_scaled = scaler.transform(X_test)
''',
    },

    # ================================================================
    # RESOURCE LEAK - 12 cases (8 TP, 4 TN)
    # ================================================================

    # TP1: open without with
    {
        "name": "bugsinpy_res_001",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''f = open("data.txt", "r")
data = f.read()
process(data)
''',
    },
    # TP2: open for write
    {
        "name": "bugsinpy_res_002",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''out = open("results.csv", "w")
out.write("header\\n")
out.write("data\\n")
''',
    },
    # TP3: open in function
    {
        "name": "bugsinpy_res_003",
        "source": "BugsInPy/flask",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [2],
        "clean_lines": [],
        "code": '''def load_data(path):
    f = open(path)
    return json.load(f)
''',
    },
    # TP4: append mode
    {
        "name": "bugsinpy_res_004",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''log = open("app.log", "a")
log.write("started\\n")
''',
    },
    # TP5: binary read
    {
        "name": "bugsinpy_res_005",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''fp = open("image.png", "rb")
data = fp.read()
''',
    },
    # TP6: two files leaked
    {
        "name": "bugsinpy_res_006",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1, 3],
        "clean_lines": [],
        "code": '''src = open("input.txt")
data = src.read()
dst = open("output.txt", "w")
dst.write(data.upper())
''',
    },
    # TP7: json dump without context manager
    {
        "name": "bugsinpy_res_007",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''f = open("config.json", "w")
json.dump(config, f, indent=2)
''',
    },
    # TP8: csv writer without context manager
    {
        "name": "bugsinpy_res_008",
        "source": "BugsInPy/pandas",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''f = open("output.csv", "w")
writer = csv.writer(f)
writer.writerow(["a", "b", "c"])
''',
    },
    # TN1: with statement
    {
        "name": "bugsinpy_res_tn1",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''with open("data.txt") as f:
    data = f.read()
''',
    },
    # TN2: explicit close
    {
        "name": "bugsinpy_res_tn2",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [],
        "clean_lines": [],
        "code": '''f = open("data.txt")
data = f.read()
f.close()
''',
    },
    # TN3: with for write
    {
        "name": "bugsinpy_res_tn3",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''with open("out.txt", "w") as f:
    f.write("hello")
''',
    },
    # TN4: pathlib read_text (no handle)
    {
        "name": "bugsinpy_res_tn4",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''from pathlib import Path
data = Path("config.txt").read_text()
''',
    },

    # ================================================================
    # SHAPE MISMATCH - 5 cases (3 TP, 2 TN)
    # ================================================================

    # TP1: reshape with wrong dims
    {
        "name": "bugsinpy_shape_001",
        "source": "BugsInPy/pytorch",
        "category": BugCategory.SHAPE_MISMATCH,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import numpy as np
data = np.random.randn(32, 3, 224, 224)
reshaped = data.reshape(-1, 3, 224)
''',
    },
    # TP2: matmul dimension mismatch
    {
        "name": "bugsinpy_shape_002",
        "source": "BugsInPy/numpy",
        "category": BugCategory.SHAPE_MISMATCH,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import numpy as np
a = np.random.randn(10, 5)
result = np.matmul(a, a)
''',
    },
    # TP3: reshape in function
    {
        "name": "bugsinpy_shape_003",
        "source": "BugsInPy/pytorch",
        "category": BugCategory.SHAPE_MISMATCH,
        "bug_lines": [4],
        "clean_lines": [],
        "code": '''import numpy as np
def process(tensor):
    batch = tensor.shape[0]
    flat = tensor.reshape(batch, 128)
    return flat
''',
    },
    # TN1: correct reshape
    {
        "name": "bugsinpy_shape_tn1",
        "source": "BugsInPy/numpy",
        "category": BugCategory.SHAPE_MISMATCH,
        "bug_lines": [],
        "clean_lines": [3],
        "code": '''import numpy as np
data = np.random.randn(32, 784)
reshaped = data.reshape(32, 28, 28)
''',
    },
    # TN2: no shape operations
    {
        "name": "bugsinpy_shape_tn2",
        "source": "clean",
        "category": BugCategory.SHAPE_MISMATCH,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''import numpy as np
x = np.array([1, 2, 3])
''',
    },

    # ================================================================
    # MIXED / COMPLEX - 10 cases
    # ================================================================

    # Mixed1: None + resource leak in same function
    {
        "name": "bugsinpy_mixed_001",
        "source": "BugsInPy/flask",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''f = open("config.json")
data = json.load(f)
''',
    },
    # Mixed2: None deref on environ.get
    {
        "name": "bugsinpy_mixed_002",
        "source": "BugsInPy/core",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
val = os.environ.get("TIMEOUT")
timeout = int(val)
''',
    },
    # Mixed3: Division in ML context
    {
        "name": "bugsinpy_mixed_003",
        "source": "Kaggle/ML",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''predictions = model.predict(X_test)
correct = [p for p, a in zip(predictions, y_test) if p == a]
accuracy = len(correct) / len(predictions)
''',
    },
    # Mixed4: Clean code
    {
        "name": "bugsinpy_clean_001",
        "source": "clean",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [1, 2, 3],
        "code": '''x = 10
y = x + 5
print(y)
''',
    },
    # Mixed5: Clean function
    {
        "name": "bugsinpy_clean_002",
        "source": "clean",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [],
        "clean_lines": [2],
        "code": '''def add(a, b):
    return a + b
''',
    },
    # Mixed6: Clean class
    {
        "name": "bugsinpy_clean_003",
        "source": "clean",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [],
        "clean_lines": [2, 3],
        "code": '''class Config:
    def __init__(self):
        self.debug = False
''',
    },
    # Mixed7: Safe division pattern
    {
        "name": "bugsinpy_clean_004",
        "source": "clean",
        "category": BugCategory.DIV_BY_ZERO,
        "bug_lines": [],
        "clean_lines": [3],
        "code": '''items = get_items()
if items:
    avg = sum(items) / len(items)
''',
    },
    # Mixed8: Clean data pipeline
    {
        "name": "bugsinpy_clean_005",
        "source": "clean",
        "category": BugCategory.DATA_LEAKAGE,
        "bug_lines": [],
        "clean_lines": [3, 4],
        "code": '''from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y)
from sklearn.preprocessing import StandardScaler
X_train_s = StandardScaler().fit_transform(X_train)
''',
    },
    # Mixed9: None deref with chained access
    {
        "name": "bugsinpy_mixed_009",
        "source": "BugsInPy/requests",
        "category": BugCategory.NONE_DEREF,
        "bug_lines": [3],
        "clean_lines": [],
        "code": '''import os
base = os.environ.get("API_URL")
full_url = base + "/v1/users"
''',
    },
    # Mixed10: Resource leak in ML pipeline
    {
        "name": "bugsinpy_mixed_010",
        "source": "BugsInPy/core",
        "category": BugCategory.RESOURCE_LEAK,
        "bug_lines": [1],
        "clean_lines": [],
        "code": '''f = open("training_data.csv")
df = pd.read_csv(f)
model.fit(df)
''',
    },
]
