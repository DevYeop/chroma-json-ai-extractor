# Chroma JSON AI Extractor

LangChain, Chroma DB, and Gemini를 사용해서 사용자 입력과 Chroma DB에 저장된 JSON 문서를 비교한 뒤 적절한 값을 JSON으로 추출하는 예제입니다.

## Setup

1. 의존성을 설치합니다.

```bash
pip install -r requirements.txt
```

2. `.env` 파일의 placeholder를 실제 Gemini API 키로 바꿉니다.

```env
GOOGLE_API_KEY=your key
```

`.env`는 `.gitignore`에 포함되어 있어 GitHub에 올라가지 않습니다.

## Usage

기본 Chroma DB 경로는 `./chroma_db`, 기본 collection 이름은 `json_documents`입니다.

```bash
python -m src.ai_extractor "찾고 싶은 입력값"
```

다른 경로나 collection을 쓰려면 옵션을 지정합니다.

```bash
python -m src.ai_extractor "찾고 싶은 입력값" --chroma-path ./my_chroma --collection my_collection
```

## Output

Gemini 응답은 아래 형태의 JSON으로 파싱됩니다.

```json
{
  "selected_value": null,
  "reason": "short explanation",
  "confidence": 0.0
}
```

백엔드 또는 다른 AI 모델로 보내는 연결부는 아직 결정되지 않았기 때문에 코드에는 TODO 주석만 남겨두었습니다.
