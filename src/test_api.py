"""
MDD API 테스트 스크립트

단어 모드:
  python test_api.py word sample.wav rice /raɪs/
  python test_api.py word sample.wav hello

문장 모드:
  python test_api.py sentence sample.wav "I like rice" "/aɪ/" "/laɪk/" "/raɪs/"
  python test_api.py sentence sample.wav "I like rice"     # IPA 생략시 서버 자동 변환
"""
import base64, json, urllib.request, sys

SERVER_URL = "https://jungfam6872--crazycloud-mdd-server-web.modal.run"


def test_health():
    resp = urllib.request.urlopen(f"{SERVER_URL}/health")
    print("Health:", json.loads(resp.read()))


def _post_predict(payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{SERVER_URL}/predict",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=60)
    return json.loads(resp.read())


def _print_errors(errors):
    for e in errors:
        if e["type"] == "substitution":
            print(f"    - {e['expected']} → {e['got']} (대치)")
        elif e["type"] == "deletion":
            print(f"    - {e['expected']} 누락 (탈락)")
        elif e["type"] == "insertion":
            print(f"    - {e['got']} 추가 (삽입)")


def test_predict_word(wav_path, word, phoneme=""):
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    result = _post_predict({
        "audio_base64": audio_b64,
        "word": word,
        "pronunciation_tag": "US",
        "phoneme": phoneme,
    })

    print(f"\n=== 단어 모드 결과 ===")
    print(f"단어: {result.get('word', word)}")
    print(f"정확: {'O' if result['is_correct'] else 'X'}")
    print(f"PER:  {result['per']}%")
    if result.get("errors"):
        print("오류 목록:")
        _print_errors(result["errors"])


def test_predict_sentence(wav_path, sentence, word_ipas=None):
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    tokens = sentence.split()
    word_ipas = word_ipas or [""] * len(tokens)
    if len(word_ipas) < len(tokens):
        word_ipas = list(word_ipas) + [""] * (len(tokens) - len(word_ipas))

    result = _post_predict({
        "audio_base64": audio_b64,
        "sentence": sentence,
        "words": [
            {"text": t, "phoneme": ipa}
            for t, ipa in zip(tokens, word_ipas)
        ],
    })

    print(f"\n=== 문장 모드 결과 ===")
    print(f"문장: {result.get('sentence', sentence)}")
    print(f"전체 정확: {'O' if result['is_correct'] else 'X'}")
    print(f"전체 PER: {result['per']}%")
    print("\n[단어별]")
    for w in result.get("words", []):
        flag = "O" if w["is_correct"] else "X"
        print(f"  {flag} {w['text']:15s} PER {w['per']}%")
        if w["errors"]:
            _print_errors(w["errors"])


def usage():
    print("사용법:")
    print("  python test_api.py word <wav> <단어> [IPA]")
    print("  python test_api.py sentence <wav> \"<문장>\" [단어IPA1 단어IPA2 ...]")
    sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        usage()

    mode = sys.argv[1]
    test_health()

    if mode == "word":
        wav_path = sys.argv[2]
        word = sys.argv[3]
        phoneme = sys.argv[4] if len(sys.argv) > 4 else ""
        test_predict_word(wav_path, word, phoneme)
    elif mode == "sentence":
        wav_path = sys.argv[2]
        sentence = sys.argv[3]
        word_ipas = sys.argv[4:] if len(sys.argv) > 4 else None
        test_predict_sentence(wav_path, sentence, word_ipas)
    else:
        usage()
