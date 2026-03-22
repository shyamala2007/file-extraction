import sys
import traceback
print("Testing import...")
try:
    import sentence_transformers
    print("Import successful!")
except Exception as e:
    print("Import failed!")
    traceback.print_exc()
