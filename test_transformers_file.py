import traceback

with open("d:/shy/error_out.txt", "w") as f:
    try:
        from transformers import PreTrainedModel
        f.write("Success!\n")
    except Exception as e:
        f.write("Error:\n")
        traceback.print_exc(file=f)
