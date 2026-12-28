from django.shortcuts import render
from django.conf import settings
from functools import lru_cache
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


@lru_cache(maxsize=1)
def build_model():
    dataset_dir = Path(settings.BASE_DIR) / "dataset"

    books = pd.read_csv(
        dataset_dir / "Books.csv",
        usecols=["ISBN", "Book_Title", "Book_Author"],
        dtype=str
    ).dropna()

    ratings = pd.read_csv(
        dataset_dir / "Ratings.csv",
        usecols=["User-ID", "ISBN", "Book_Rating"],
        dtype={
            "User-ID": "int32",
            "ISBN": "str",
            "Book_Rating": "float32"
        }
    ).dropna()

    # Filter users and books
    user_counts = ratings["User-ID"].value_counts()
    book_counts = ratings["ISBN"].value_counts()

    ratings = ratings[
        ratings["User-ID"].isin(
            user_counts[user_counts >= 200].index
        )
        & ratings["ISBN"].isin(
            book_counts[book_counts >= 100].index
        )
    ]

    # Match ratings with available books
    ratings = ratings[
        ratings["ISBN"].isin(books["ISBN"])
    ]

    # Create a memory-efficient sparse matrix
    book_codes, isbn_list = pd.factorize(ratings["ISBN"])
    user_codes, user_list = pd.factorize(ratings["User-ID"])

    matrix = csr_matrix(
        (
            ratings["Book_Rating"].values,
            (book_codes, user_codes)
        ),
        shape=(len(isbn_list), len(user_list))
    )

    title_map = books.drop_duplicates("ISBN").set_index(
        "ISBN"
    )["Book_Title"]

    titles = [title_map.loc[isbn] for isbn in isbn_list]

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )
    model.fit(matrix)

    return model, matrix, titles


def RecommendBook(request):
    return render(request, "AdminApp/RecommendBook.html")


def RecommendAction(request):
    if request.method != "POST":
        return RecommendBook(request)

    bname = request.POST.get("bname", "").strip()

    model, matrix, titles = build_model()

    title_lookup = {
        title.strip().casefold(): i
        for i, title in enumerate(titles)
    }

    index = title_lookup.get(bname.casefold())

    if index is None:
        return render(
            request,
            "AdminApp/RecommendBook.html",
            {"msg": "Book not found. Check the exact title."}
        )

    distance, indices = model.kneighbors(
        matrix[index],
        n_neighbors=min(6, len(titles))
    )

    recommendations = [
        [titles[i], float(d)]
        for i, d in zip(indices[0], distance[0])
        if i != index
    ][:5]

    context = {
        "book": [bname, recommendations]
    }

    return render(
        request,
        "AdminApp/Recommended.html",
        context
    )
