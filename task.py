import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Завантаження набору даних
try:
    data = pd.read_csv(r"D:\Python\Neoversity\ML\HW_6\goit_ml_dz_topic_6\weatherAUS.csv")
except FileNotFoundError:
    print("Файл не знайдено. Перевірте шлях до набору даних.")
    # Для демонстрації створимо порожній df або вийдемо
    exit()

print(data.head())
# 3.1 Видалення ознак з великою кількістю пропущених значень (поріг 30%)
threshold = 0.3
data = data.dropna(thresh=len(data) * (1 - threshold), axis=1)

# 3.3 Зміна типу колонки Date та створення Year і Month
data['Date'] = pd.to_datetime(data['Date'])
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month.astype(str) # Місяць як категорія

# Визначимо цільову змінну
target = 'RainTomorrow'
if target in data.columns:
    data = data.dropna(subset=[target]) # Видаляємо рядки без цільової мітки

# 3.2 Розділення на числові та категоріальні ознаки (початкове)
# Видаляємо Date, бо ми вже витягли з неї Year/Month
X = data.drop(columns=[target, 'Date'])
y = data[target]

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

# 3.4 Переміщення Year до числових, а Month вже в категоріальних
if 'Year' in cat_cols:
    cat_cols.remove('Year')
if 'Year' not in num_cols:
    num_cols.append('Year')
if 'Month' not in cat_cols:
    cat_cols.append('Month')

# 3.5 Розділення на тренувальну і тестову вибірки за останнім роком
max_year = X['Year'].max()
train_mask = X['Year'] < max_year
test_mask = X['Year'] == max_year

X_train_raw, X_test_raw = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

# --- ОБРОБКА ДАНИХ ---

# 4. Відновлення пропущених даних (SimpleImputer)
num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')

X_train_num = num_imputer.fit_transform(X_train_raw[num_cols])
X_test_num = num_imputer.transform(X_test_raw[num_cols])

X_train_cat = cat_imputer.fit_transform(X_train_raw[cat_cols])
X_test_cat = cat_imputer.transform(X_test_raw[cat_cols])

# 5. Нормалізація числових ознак (StandardScaler)
scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train_num)
X_test_num_scaled = scaler.transform(X_test_num)

# 6. Кодування категоріальних ознак (OneHotEncoder)
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_cat_encoded = encoder.fit_transform(X_train_cat)
X_test_cat_encoded = encoder.transform(X_test_cat)

# 7. Об'єднання підмножин
X_train = np.hstack([X_train_num_scaled, X_train_cat_encoded])
X_test = np.hstack([X_test_num_scaled, X_test_cat_encoded])

# Навчання моделі LogisticRegression
clf = LogisticRegression(solver='liblinear', max_iter=1000)
clf.fit(X_train, y_train)

# Передбачення
y_pred = clf.predict(X_test)

# 8. Розрахунок метрик
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# --- ВИСНОВКИ ---
report = classification_report(y_test, y_pred, output_dict=True)
current_precision = report['Yes']['precision']
current_recall = report['Yes']['recall']

print(f"\nПорівняння з базовою моделлю:")
print(f"Поточна точність (Precision): {current_precision:.2f} vs 0.51")
print(f"Поточна чутливість (Recall): {current_recall:.2f} vs 0.76")