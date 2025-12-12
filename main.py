from perform_ocr import pdf_to_txt

input_file = "C:/Users/91736/Downloads/79177.pdf"
outputsetname = 'TEST-3'

# Layout elements
tables = True
equations = True
figures = True

lang = 'bn'
pdf_to_txt(input_file, outputsetname, lang, enable_tables = tables, enable_equations = equations, enable_figures = figures)