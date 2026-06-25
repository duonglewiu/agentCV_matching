import opendataloader_pdf

result = opendataloader_pdf.convert(
    input_path=["Lê Tuấn Ngọc - Unity Develop (4).pdf"],
    output_dir="output/",
    format="markdown,json"
)
print(result)