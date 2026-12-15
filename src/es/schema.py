def build_ticket_index_mapping(embedding_dims: int) -> dict:
    return {
        "settings": {
            "analysis": {
                "filter": {
                    "catalan_elision": {
                        "type": "elision",
                        "articles": ["d", "l", "m", "n", "s", "t"],
                        "articles_case": True,
                    },
                    "catalan_stop": {
                        "type": "stop",
                        "stopwords": "_catalan_",
                    },
                    "catalan_stemmer": {
                        "type": "stemmer",
                        "language": "catalan",
                    },
                    "spanish_stop": {
                        "type": "stop",
                        "stopwords": "_spanish_",
                    },
                    "spanish_stemmer": {
                        "type": "stemmer",
                        "language": "spanish",
                    },
                },
                "analyzer": {
                    "name_folded": {
                        "tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding"],
                    },
                    "ca_folded": {
                        "tokenizer": "standard",
                        "filter": [
                            "catalan_elision",
                            "lowercase",
                            "asciifolding",
                            "catalan_stop",
                            "catalan_stemmer",
                        ],
                    },
                    "es_folded": {
                        "tokenizer": "standard",
                        "filter": [
                            "lowercase",
                            "asciifolding",
                            "spanish_stop",
                            "spanish_stemmer",
                        ],
                    },
                },
            }
        },
        "mappings": {
            "properties": {
                "url": {"type": "keyword"},
                "number": {"type": "keyword"},
                "content_hash": {"type": "keyword"},
                "subject": {
                    "type": "text",
                    "fields": {
                        "ca": {"type": "text", "analyzer": "ca_folded"},
                        "es": {"type": "text", "analyzer": "es_folded"},
                        "keyword": {"type": "keyword"},
                    },
                },
                "solicitant": {
                    "type": "text",
                    "analyzer": "name_folded",
                    "fields": {
                        "keyword": {"type": "keyword"},
                    },
                },
                "creation_date": {"type": "date"},
                "text": {
                    "type": "text",
                    "fields": {
                        "ca": {"type": "text", "analyzer": "ca_folded"},
                        "es": {"type": "text", "analyzer": "es_folded"},
                    },
                },
                "chunks": {
                    "type": "nested",
                    "properties": {
                        "id": {"type": "keyword"},
                        "chunk_index": {"type": "integer"},
                        "text": {"type": "text"},
                        "embedding": {
                            "type": "dense_vector",
                            "dims": embedding_dims,
                            "index": True,
                            "similarity": "cosine",
                        },
                    },
                },
            }
        },
    }
