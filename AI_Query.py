# -*- coding: utf-8 -*-

import json
import yaml
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Step 1: Load schema
def load_schema(file_path, format='json'):
    with open(file_path, 'r') as file:
        if format == 'json':
            schema = json.load(file)
        elif format == 'yaml':
            schema = yaml.safe_load(file)
        else:
            raise ValueError("Unsupported format")
    return schema


# Step 2: Extract keywords from user query
def extract_keywords(query):
    query = re.sub(r'[^\w\s]', '', query)
    return query.lower().split()


# Step 3: Compute similarity between query and tables
def compute_relevance_scores(query_keywords, schema):
    relevance_scores = {}

    for table in schema["tables"]:
        table_name = table["name"]
        table_text = ' '.join([table_name] + list(table["columns"].keys()))

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([table_text, " ".join(query_keywords)])

        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        relevance_scores[table_name] = similarity

    return relevance_scores


# Step 4: Filter relevant tables
def filter_tables(schema, relevance_scores, threshold=0.05):
    return [
        table for table in schema["tables"]
        if relevance_scores.get(table["name"], 0) >= threshold
    ]


# Main Program
def main():
    schema_path = "database_schema.json"
    output_path = "filtered_schema.json"

    schema = load_schema(schema_path)

    query = input("Enter your query: ")

    query_keywords = extract_keywords(query)
    relevance_scores = compute_relevance_scores(query_keywords, schema)
    filtered_schema = filter_tables(schema, relevance_scores)

    # Save output
    with open(output_path, "w") as f:
        json.dump(filtered_schema, f, indent=4)

    print("\nRelevant Tables:")
    print(json.dumps(filtered_schema, indent=4))


if __name__ == "__main__":
    main()
