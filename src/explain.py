MAX_WORDS = 60


def explain(predictor, text, temperature=None, max_words=MAX_WORDS):
    """Score each word by how much removing it lowers the predicted class probability.

    Positive scores mark words that support the predicted label and negative
    scores mark words that work against it. Only the first max_words words
    are scored, to keep the number of model calls small.
    """
    words = text.split()
    analysed = min(len(words), max_words)
    variants = [" ".join(words)] + [
        " ".join(words[:index] + words[index + 1 :]) for index in range(analysed)
    ]
    probabilities = predictor.probabilities(variants, temperature)
    best = int(probabilities[0].argmax())
    scores = probabilities[0, best] - probabilities[1:, best]
    return {
        "label": predictor.labels[best],
        "confidence": float(probabilities[0, best]),
        "words": words,
        "scores": scores.tolist(),
        "truncated": len(words) > analysed,
    }