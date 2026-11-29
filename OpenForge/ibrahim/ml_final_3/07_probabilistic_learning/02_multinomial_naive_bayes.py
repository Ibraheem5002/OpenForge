from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
texts=['team won football match','great goal player','team played well','new phone good camera','computer software update','phone battery good']
labels=['sports','sports','sports','technology','technology','technology']
m=make_pipeline(CountVectorizer(),MultinomialNB()); m.fit(texts,labels)
print(m.predict(['player scored a goal','new computer software'])); print(m.predict_proba(['player scored a goal']))
