import traceback

if __name__ == '__main__':
    try:
        from transformers import PreTrainedModel
        print("Success!")
    except Exception as e:
        print("Error:")
        traceback.print_exc()
