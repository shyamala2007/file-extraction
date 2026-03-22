import requests
import json
import os

print('--- DOCUMIND AI PIPELINE TEST ---')
try:
    print('1. Uploading PDF...')
    with open(r'd:\shy\uploads\169b736f-cad9-4445-a2da-7d3b66b82529_final  .pdf', 'rb') as f:
        upload_res = requests.post('http://localhost:8000/upload', files={'file': ('demo.pdf', f)}).json()
        upload_id = upload_res['upload_id']
        print(f'   -> Uploaded successfully. ID: {upload_id}')

    print('2. Running Pipeline (OCR -> Clean -> PII -> Chunk -> Embed -> Chroma)...')
    process_res = requests.post('http://localhost:8000/process', json={'upload_id': upload_id}).json()

    print('3. Pipeline Result Summary:')
    if 'steps' in process_res:
        steps = process_res['steps']
        print(f'   - OCR         : {steps.get("ocr", {}).get("pages", 0)} pages, {steps.get("ocr", {}).get("chars_extracted", 0)} chars')
        print(f'   - Cleaning    : {steps.get("cleaning", {}).get("reduction_pct", 0)}% noise reduced')
        print(f'   - PII Found   : {steps.get("pii_redaction", {}).get("total_redacted", 0)} items hidden')
        print(f'   - Chunks      : {steps.get("chunking", {}).get("num_chunks", 0)} overlapping text chunks')
        print(f'   - Embeddings  : {steps.get("embedding", {}).get("num_embeddings", 0)} vectors of dimension {steps.get("embedding", {}).get("embedding_dim", 0)}')
        print(f'   - ChromaDB    : {steps.get("vector_storage", {}).get("chunks_stored", 0)} chunks stored locally')
        print(f'   - Total Time  : {process_res.get("total_duration_s", 0)} seconds')
    else:
        print('Error parsing output:', process_res)

    print('\n4. Testing Semantic Search for "data privacy"...')
    search_res = requests.get('http://localhost:8000/search?q=data privacy&top_k=2').json()
    if 'results' in search_res:
        for i, item in enumerate(search_res['results']):
            score = round(item.get('score', 0) * 100, 1)
            print(f'   Result {i+1} : Score {score}% | {item.get("text", "")[:80]}...')
    else:
        print('Search failed:', search_res)

    print('--- TEST COMPLETE ---')
except Exception as e:
    print(f"Test failed with error: {str(e)}")
