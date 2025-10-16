import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
import joblib

# Create a folder to save plots
os.makedirs("plots", exist_ok=True)

# Load your data
df = pd.read_csv(r"C:\Users\AKSHAY\Documents\product-sentiment\data\product_reviews.csv")

# Create text length column
df['text_length'] = df['review'].apply(len)

# Basic stats
print("Mean text length:", df['text_length'].mean())
print("Median text length:", df['text_length'].median())
print("Mode text length:", df['text_length'].mode()[0])

# Box plot of text length by label
plt.figure(figsize=(8,6))
sns.boxplot(x="label", y="text_length", data=df)
plt.title("Box Plot of Review Length by Sentiment")
plt.xlabel("Sentiment Label")
plt.ylabel("Review Length")
plt.savefig("plots/Box_Plot.png")
plt.show()

# Convert text into features using TF-IDF
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df['review'])
y = df['label']

# Train Decision Tree
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)

# Save trained model
joblib.dump(clf, "models/sentiment_dt.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

# Visualize Decision Tree
plt.figure(figsize=(20,10))
plot_tree(clf, filled=True, feature_names=vectorizer.get_feature_names_out(), class_names=['Negative', 'Positive'], fontsize=10)
plt.title("Decision Tree Visualization")
plt.savefig("plots/Decision_Tree.png")
plt.show()

# Confusion Matrix
y_pred = clf.predict(X)
cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative','Positive'])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("plots/Confusion_Matrix.png")
plt.show()
