import os
import easyocr
import re
from pdf2image import convert_from_path
import cv2
from bs4 import BeautifulSoup
import time
import sys
from tables import get_table_hocrs
from figures import detect_figures
from equations import get_equation_hocrs
from config import output_dir, config_dir
import shutil



def parse_boolean(b):
    return b == "True"


def simple_counter_generator(prefix="", suffix=""):
    i = 400
    while True:
        i += 1
        yield f"{prefix}{i}{suffix}"


class SmartEasyOCRManager:
    def __init__(self):
        self.readers = {}
        # Complete EasyOCR language mapping with compatibility groups
        self.language_groups = {
            # Languages that can work together
            'compatible_main': {
                'en', 'hi', 'bn', 'kn', 'mr', 'ne', 'as', 'gom', 'new', 'mai',
                'mah', 'bh', 'bho', 'ang', 'sck', 'ur', 'es', 'fr', 'de', 'it',
                'pt', 'nl', 'da', 'sv', 'no', 'is', 'ga', 'cy', 'mt', 'sq', 'hr',
                'sl', 'sk', 'cs', 'pl', 'hu', 'ro', 'et', 'lv', 'lt', 'af', 'sw',
                'tl', 'ms', 'id', 'tr', 'az', 'uz', 'ku', 'la', 'oc'
            },
            # Languages that only work with English
            'english_only_pairs': {
                'ta': ['en', 'ta'],
                'te': ['en', 'te'],
                'th': ['en', 'th'],
                'vi': ['en', 'vi'],
                'ko': ['en', 'ko'],
                'ja': ['en', 'ja'],
                'ch_sim': ['en', 'ch_sim'],
                'ch_tra': ['en', 'ch_tra'],
            },
            'cyrillic': {
                'en', 'ru', 'bg', 'uk', 'be', 'rs_cyrillic', 'mn', 'kbd', 'che',
                'inh', 'ava', 'dar', 'lbe', 'lez', 'tab', 'abq', 'ady'
            },
            # Arabic script
            'arabic': {
                'en', 'ar', 'fa', 'ur'
            }
        }

    def get_compatible_languages(self, requested_langs):
        requested_set = set(requested_langs)

        # Checking for English-only pairs first
        for lang, pair in self.language_groups['english_only_pairs'].items():
            if lang in requested_set:
                print(f"Using English-only pair for {lang}: {pair}")
                return pair

        # Check if all requested languages are in compatible_main
        if requested_set.issubset(self.language_groups['compatible_main']):
            return list(requested_set)

        # Check cyrillic group
        if requested_set.issubset(self.language_groups['cyrillic']):
            return list(requested_set)

        # Check arabic group
        if requested_set.issubset(self.language_groups['arabic']):
            return list(requested_set)

        # Fallback: use intersection with compatible_main + English
        compatible = requested_set.intersection(self.language_groups['compatible_main'])
        if compatible:
            result = list(compatible)
            if 'en' not in result:
                result.append('en')
            return result

        # Ultimate fallback
        return ['en']

    def initialize_reader(self, requested_langs, use_gpu=True):
        lang_key = '_'.join(sorted(requested_langs))

        if lang_key not in self.readers:
            compatible_langs = self.get_compatible_languages(requested_langs)
            print(f"Requested: {requested_langs}")
            print(f"Using compatible languages: {compatible_langs}")

            try:
                if use_gpu:
                    try:
                        self.readers[lang_key] = easyocr.Reader(compatible_langs, gpu=True)
                        print("EasyOCR initialized with GPU")
                    except Exception as gpu_error:
                        print(f"GPU failed: {gpu_error}, trying CPU...")
                        self.readers[lang_key] = easyocr.Reader(compatible_langs, gpu=False)
                        print("EasyOCR initialized with CPU")
                else:
                    self.readers[lang_key] = easyocr.Reader(compatible_langs, gpu=False)
                    print("EasyOCR initialized with CPU")
            except Exception as e:
                print(f"Error with languages {compatible_langs}: {e}")
                print("Falling back to English only")
                self.readers[lang_key] = easyocr.Reader(['en'], gpu=False)
        return self.readers[lang_key]
def get_easyocr_languages(tesseract_lang):
    # Complete mapping from Tesseract to EasyOCR
    lang_mapping = {
        # English and European
        'en': ['en'], 'eng': ['en'],
        'es': ['es'], 'spa': ['es'],
        'fr': ['fr'], 'fra': ['fr'], 'fre': ['fr'],
        'de': ['de'], 'deu': ['de'], 'ger': ['de'],
        'it': ['it'], 'ita': ['it'],
        'pt': ['pt'], 'por': ['pt'],
        'nl': ['nl'], 'nld': ['nl'], 'dut': ['nl'],
        'da': ['da'], 'dan': ['da'],
        'sv': ['sv'], 'swe': ['sv'],
        'no': ['no'], 'nor': ['no'],
        'is': ['is'], 'isl': ['is'], 'ice': ['is'],
        'ga': ['ga'], 'gle': ['ga'],
        'cy': ['cy'], 'cym': ['cy'], 'wel': ['cy'],
        'mt': ['mt'], 'mlt': ['mt'],
        'sq': ['sq'], 'sqi': ['sq'], 'alb': ['sq'],
        'hr': ['hr'], 'hrv': ['hr'],
        'sl': ['sl'], 'slv': ['sl'],
        'sk': ['sk'], 'slk': ['sk'], 'slo': ['sk'],
        'cs': ['cs'], 'ces': ['cs'], 'cze': ['cs'],
        'pl': ['pl'], 'pol': ['pl'],
        'hu': ['hu'], 'hun': ['hu'],
        'ro': ['ro'], 'ron': ['ro'], 'rum': ['ro'],
        'et': ['et'], 'est': ['et'],
        'lv': ['lv'], 'lav': ['lv'],
        'lt': ['lt'], 'lit': ['lt'],
        'af': ['af'], 'afr': ['af'],
        # Indian Languages
        'hi': ['hi'], 'hin': ['hi'],  # Hindi
        'bn': ['bn'], 'ben': ['bn'],  # Bengali
        'ta': ['ta'], 'tam': ['ta'],  # Tamil
        'te': ['te'], 'tel': ['te'],  # Telugu
        'kn': ['kn'], 'kan': ['kn'],  # Kannada
        'mr': ['mr'], 'mar': ['mr'],  # Marathi
        'ur': ['ur'], 'urd': ['ur'],  # Urdu
        'ne': ['ne'], 'nep': ['ne'],  # Nepali
        'as': ['as'], 'asm': ['as'],  # Assamese
        'gom': ['gom'],  # Goan Konkani
        'new': ['new'],  # Newari
        'mai': ['mai'],  # Maithili
        'mah': ['mah'],  # Magahi
        'bh': ['bh'],  # Bihari
        'bho': ['bho'],  # Bhojpuri
        'ang': ['ang'],  # Angika
        'sck': ['sck'],  # Nagpuri
        # Asian Languages
        'zh': ['ch_sim'], 'chi': ['ch_sim'], 'zh_cn': ['ch_sim'],
        'zh_tw': ['ch_tra'], 'zh_hk': ['ch_tra'],
        'ja': ['ja'], 'jpn': ['ja'],  # Japanese
        'ko': ['ko'], 'kor': ['ko'],  # Korean
        'th': ['th'], 'tha': ['th'],  # Thai
        'vi': ['vi'], 'vie': ['vi'],  # Vietnamese
        'ms': ['ms'], 'msa': ['ms'], 'may': ['ms'],  # Malay
        'id': ['id'], 'ind': ['id'],  # Indonesian
        'tl': ['tl'], 'fil': ['tl'],  # Tagalog/Filipino
        # Arabic and Middle Eastern
        'ar': ['ar'], 'ara': ['ar'],  # Arabic
        'fa': ['fa'], 'per': ['fa'], 'fas': ['fa'],  # Persian
        'tr': ['tr'], 'tur': ['tr'],  # Turkish
        'az': ['az'], 'aze': ['az'],  # Azerbaijani
        'uz': ['uz'], 'uzb': ['uz'],  # Uzbek
        'ku': ['ku'], 'kur': ['ku'],  # Kurdish
        # Cyrillic
        'ru': ['ru'], 'rus': ['ru'],  # Russian
        'uk': ['uk'], 'ukr': ['uk'],  # Ukrainian
        'bg': ['bg'], 'bul': ['bg'],  # Bulgarian
        'be': ['be'], 'bel': ['be'],  # Belarusian
        'rs_cyrillic': ['rs_cyrillic'],  # Serbian Cyrillic
        'rs_latin': ['rs_latin'],  # Serbian Latin
        'mn': ['mn'], 'mon': ['mn'],  # Mongolian
        # Caucasian Languages
        'kbd': ['kbd'],  # Kabardian
        'che': ['che'],  # Chechen
        'inh': ['inh'],  # Ingush
        'ava': ['ava'],  # Avar
        'dar': ['dar'],  # Dargwa
        'lbe': ['lbe'],  # Lak
        'lez': ['lez'],  # Lezghian
        'tab': ['tab'],  # Tabassaran
        'abq': ['abq'],  # Abaza
        'ady': ['ady'],  # Adyghe
        # African
        'sw': ['sw'], 'swa': ['sw'],  # Swahili
        # Classical
        'la': ['la'], 'lat': ['la'],  # Latin
        'oc': ['oc'], 'oci': ['oc'],  # Occitan
    }
    if '+' in tesseract_lang:
        langs = tesseract_lang.split('+')
    elif ',' in tesseract_lang:
        langs = tesseract_lang.split(',')
    else:
        langs = [tesseract_lang]
    easyocr_langs = []
    for lang in langs:
        lang = lang.strip().lower()
        if lang in lang_mapping:
            easyocr_langs.extend(lang_mapping[lang])
        else:
            print(f"Warning: Language '{lang}' not found in mapping")
    result = list(set(easyocr_langs))
    if not result:
        result = ['en']
    elif 'en' not in result and len(result) > 1:
        result.append('en')  # Add English for better compatibility
    return result

def initialize_easyocr_reader(lang, use_gpu=True):
    try:
        easyocr_langs = get_easyocr_languages(lang)
        print(f"Mapped '{lang}' to EasyOCR languages: {easyocr_langs}")
        manager = SmartEasyOCRManager()
        reader = manager.initialize_reader(easyocr_langs, use_gpu)
        return reader
    except Exception as e:
        print(f"Error initializing EasyOCR with language '{lang}': {e}")
        print("Falling back to English-only EasyOCR")
        return easyocr.Reader(['en'], gpu=False)

def pdf_to_txt(orig_pdf_path, project_folder_name, lang, enable_tables, enable_equations, enable_figures):
    outputDirIn = output_dir
    outputDirectory = outputDirIn + project_folder_name
    print('output directory is ', outputDirectory)
    # Create directories
    print('cwd is ', os.getcwd())
    if not os.path.exists(outputDirectory):
        os.mkdir(outputDirectory)
    if not os.path.exists(outputDirectory + "/Images"):
        os.mkdir(outputDirectory + "/Images")
    imagesFolder = outputDirectory + "/Images"
    imageConvertOption = 'True'
    print("converting pdf to images")
    jpegopt = {
        "quality": 100,
        "progressive": True,
        "optimize": False
    }
    output_file = simple_counter_generator("page", ".jpg")
    print('orig pdf path is', orig_pdf_path)
    print('cwd is', os.getcwd())
    print("orig_pdf_path is", orig_pdf_path)
    if (parse_boolean(imageConvertOption)):
        convert_from_path(orig_pdf_path, output_folder=imagesFolder, dpi=300, fmt='jpeg', jpegopt=jpegopt,
                          output_file=output_file)
    print("images created.")
    print("Now we will OCR")
    os.environ['IMAGESFOLDER'] = imagesFolder
    os.environ['OUTPUTDIRECTORY'] = outputDirectory
    print("Selected language model " + lang)
    os.environ['CHOSENMODEL'] = lang
    # Create required directories
    directories = ["/CorrectorOutput", "/Comments", "/VerifierOutput", "/Inds", "/Dicts", "/Cropped_Images",
                   "/MaskedImages"]
    for directory in directories:
        dir_path = outputDirectory + directory
        if not os.path.exists(dir_path):
            os.mkdir(dir_path)
            if directory in ["/CorrectorOutput", "/Comments", "/VerifierOutput", "/Inds", "/Dicts"]:
                open(dir_path + '/README.md', 'a').close()
    # Handle config file copying
    try:
        if os.name == 'nt':  # Windows
            import shutil as config_shutil
            config_shutil.copy(os.path.join(config_dir, 'project.xml'), outputDirectory)
        else:  # Unix/Linux
            os.system(f'cp {config_dir}project.xml {outputDirectory}')
    except Exception as e:
        print(f"Warning: Could not copy config file: {e}")
    individualOutputDir = outputDirectory + "/Inds"
    startOCR = time.time()
    # Initialize EasyOCR reader with smart language handling
    print(f"Initializing EasyOCR for language: {lang}")
    reader = initialize_easyocr_reader(lang)
    for imfile in os.listdir(imagesFolder):
        if not (imfile.endswith('.jpg') or imfile.endswith('.jpeg') or imfile.endswith('.png')):
            continue
        finalimgtoocr = imagesFolder + "/" + imfile
        # Extract page number
        match = re.search(r'-(\d+)\.', imfile)
        if match:
            page = int(match.group(1))
        else:
            match2 = re.search(r'(\d+)', imfile)
            page = int(match2.group(1)) if match2 else 0
            if not match2:
                print(f"[Warning] Could not extract page number from filename: {imfile}")
        # Get tables
        fullpathimgfile = imagesFolder + '/' + imfile
        if enable_tables:
            tabledata = get_tables_from_page(fullpathimgfile, lang, reader)
        else:
            tabledata = []
        # Handle table masking
        if len(tabledata) > 0:
            img = cv2.imread(imagesFolder + "/" + imfile)
            if img is not None:
                for entry in tabledata:
                    bbox = entry[1]
                    tab_x, tab_y, tab_x2, tab_y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    img_x, img_y, img_x2, img_y2 = int(tab_x), int(tab_y), int(tab_x2), int(tab_y2)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (255, 255, 255), -1)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (25, 25, 255), 1)
                finalimgfile = outputDirectory + "/MaskedImages/" + imfile[:-4] + '_filtered.jpg'
                cv2.imwrite(finalimgfile, img)
                finalimgtoocr = finalimgfile
        # Handle equations
        if enable_equations:
            eqdata = get_equation_hocrs(fullpathimgfile, outputDirectory, page)
        else:
            eqdata = []
        if len(eqdata) > 0:
            img = cv2.imread(finalimgtoocr)
            if img is not None:
                for entry in eqdata:
                    bbox = entry[1]
                    tab_x, tab_y, tab_x2, tab_y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    img_x, img_y, img_x2, img_y2 = int(tab_x), int(tab_y), int(tab_x2), int(tab_y2)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (255, 255, 255), -1)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (255, 25, 25), 1)
                finalimgfile = outputDirectory + "/MaskedImages/" + imfile[:-4] + '_filtered.jpg'
                cv2.imwrite(finalimgfile, img)
                finalimgtoocr = finalimgfile
        # Handle figures
        if enable_figures:
            figuredata = get_images_from_page_image(outputDirectory, imfile, page)
        else:
            figuredata = []
        if len(figuredata) > 0:
            img = cv2.imread(finalimgtoocr)
            if img is not None:
                for entry in figuredata:
                    bbox = entry[1]
                    tab_x, tab_y, tab_x2, tab_y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    img_x, img_y, img_x2, img_y2 = int(tab_x), int(tab_y), int(tab_x2), int(tab_y2)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (255, 255, 255), -1)
                    cv2.rectangle(img, (img_x, img_y), (img_x2, img_y2), (25, 255, 25), 1)
                finalimgfile = outputDirectory + "/MaskedImages/" + imfile[:-4] + '_filtered.jpg'
                cv2.imwrite(finalimgfile, img)
                finalimgtoocr = finalimgfile
        print(f'Processing OCR for image: {finalimgtoocr}')
        # EasyOCR text extraction
        try:
            result_simple = reader.readtext(imagesFolder + "/" + imfile, detail=0, paragraph=True)
            txt = ' '.join(result_simple) if result_simple else "No text detected"
            print(f"Extracted {len(result_simple)} text blocks from {imfile}")
        except Exception as e:
            print(f"Error during EasyOCR text extraction for {imfile}: {e}")
            txt = "Error during text extraction"
        with open(individualOutputDir + '/' + imfile[:-4] + '.txt', 'w', encoding='utf-8') as f:
            f.write(txt)
        # EasyOCR detailed extraction for HOCR
        try:
            result = reader.readtext(finalimgtoocr, detail=1, paragraph=False)
            print(f"EasyOCR found {len(result)} text elements in {imfile}")
        except Exception as e:
            print(f"Error during EasyOCR HOCR extraction for {imfile}: {e}")
            result = []
        # Create HOCR structure
        hocr_template = """<html xmlns="http://www.w3.org/1999/xhtml">
        <head>
            <title>EasyOCR HOCR</title>
            <meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>
        </head>
        <body>
            <div class='ocr_page' id='page_1' title='bbox 0 0 1000 1000'>
                <div class='ocr_carea' id='block_1'>
                    <p class='ocr_par' id='par_1'>
                    </p>
                </div>
            </div>
        </body>
        </html>"""
        soup = BeautifulSoup(hocr_template, "html.parser")
        p_tag = soup.find('p', {'id': 'par_1'})
        if len(result) > 0:
            # Group words into lines
            lines = {}
            for i, (bbox, text, confidence) in enumerate(result):
                try:
                    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = bbox
                    left = int(min(x1, x4))
                    top = int(min(y1, y2))
                    right = int(max(x2, x3))
                    bottom = int(max(y3, y4))
                    line_y = round(top / 10) * 10
                    if line_y not in lines:
                        lines[line_y] = []
                    lines[line_y].append({
                        'bbox': [left, top, right, bottom],
                        'text': str(text),
                        'id': i + 1,
                        'confidence': confidence
                    })
                except Exception as e:
                    print(f"Error processing bbox for text '{text}': {e}")
                    continue
            # Create line spans
            line_count = 1
            for line_y in sorted(lines.keys()):
                if len(lines[line_y]) > 0:
                    try:
                        min_x = min(w["bbox"][0] for w in lines[line_y])
                        max_x = max(w["bbox"][2] for w in lines[line_y])
                        max_y = max(w["bbox"][3] for w in lines[line_y])
                        line_span = soup.new_tag('span', attrs={
                            'class': 'ocr_line',
                            'id': f'line_{line_count}',
                            'title': f'bbox {min_x} {line_y} {max_x} {max_y}'
                        })
                        # Add words to line
                        for word_data in sorted(lines[line_y], key=lambda x: x['bbox'][0]):
                            word_span = soup.new_tag('span', attrs={
                                'class': 'ocrx_word',
                                'id': f'word_{word_data["id"]}',
                                'title': f'bbox {word_data["bbox"][0]} {word_data["bbox"][1]} {word_data["bbox"][2]} {word_data["bbox"][3]}; x_wconf {int(word_data["confidence"] * 100)}'
                            })
                            word_span.string = word_data['text']
                            line_span.append(word_span)
                            line_span.append(' ')
                        p_tag.append(line_span)
                        p_tag.append('\n')
                        line_count += 1
                    except Exception as e:
                        print(f"Error creating line span for line_y {line_y}: {e}")
                        continue
        # Add tables, equations, and figures
        for data_list, element_type in [(tabledata, 'table'), (eqdata, 'equation'), (figuredata, 'figure')]:
            if len(data_list) > 0:
                for entry in data_list:
                    try:
                        if element_type == 'figure':
                            imghocr = entry[0]
                            img_element = BeautifulSoup(imghocr, 'html.parser')
                            position = entry[1][1]
                        else:
                            img_element = entry[0]
                            position = entry[1][1]
                        inserted = False
                        for elem in soup.find_all('span', class_="ocr_line"):
                            try:
                                find_all_ele = elem.attrs["title"].split(" ")
                                line_position = int(find_all_ele[2])
                                if position < line_position:
                                    elem.insert_before(img_element)
                                    inserted = True
                                    break
                            except Exception:
                                continue
                        if not inserted:
                            p_tag.append(img_element)
                    except Exception as e:
                        print(f"Error inserting {element_type} element: {e}")
        # Write HOCR file
        hocrfile = os.path.join(individualOutputDir, imfile[:-4] + '.hocr')
        try:
            with open(hocrfile, 'w', encoding='utf-8') as f:
                f.write(str(soup))
                f.flush()
            print(f"Successfully wrote HOCR file: {hocrfile}")
        except Exception as e:
            print(f"Error writing HOCR file {hocrfile}: {e}")
    # Copy and rename files
    ocr_only = True
    if ocr_only:
        correctorFolder = os.path.join(outputDirectory, "CorrectorOutput")
        for hocrfile in os.listdir(individualOutputDir):
            if hocrfile.endswith(".hocr"):
                try:
                    src = os.path.join(individualOutputDir, hocrfile)
                    dst = os.path.join(correctorFolder, hocrfile)
                    shutil.copy(src, dst)
                except Exception as e:
                    print(f"Error copying {hocrfile}: {e}")

        for hocrfile in os.listdir(correctorFolder):
            if hocrfile.endswith(".hocr"):
                try:
                    hocr_path = os.path.join(correctorFolder, hocrfile)
                    html_path = os.path.join(correctorFolder, hocrfile.replace(".hocr", ".html"))
                    if os.path.exists(html_path):
                        os.remove(html_path)
                    os.rename(hocr_path, html_path)
                except Exception as e:
                    print(f"Error renaming {hocrfile}: {e}")
    endOCR = time.time()
    ocr_duration = round((endOCR - startOCR), 3)
    image_count = len([f for f in os.listdir(imagesFolder) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f'Done with OCR of {project_folder_name} of {image_count} pages in {ocr_duration} seconds')
    return outputDirectory

def get_tables_from_page(fullpathimgfile, lang, reader):
    try:
        result = get_table_hocrs(fullpathimgfile, lang, reader)
        print(f'{fullpathimgfile} has {len(result)} tables extracted')
        return result
    except Exception as e:
        print(f"Error getting tables from {fullpathimgfile}: {e}")
        return []
def get_images_from_page_image(outputDirectory, imfile, pagenumber):
    try:
        final_img_file = outputDirectory + '/Images/' + imfile
        bboxes = detect_figures(final_img_file)
        image = cv2.imread(final_img_file)
        result = []
        figure_count = 0
        if image is not None:
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                cropped_image = image[y1: y2, x1: x2]
                image_file_name = '/Cropped_Images/figure_' + str(pagenumber) + '_' + str(figure_count) + '.jpg'
                cv2.imwrite(outputDirectory + image_file_name, cropped_image)
                figure_count += 1
                bbox = [x1, y1, x2, y2]
                imagehocr = f"<img class=\"ocr_im\" title=\"bbox {x1} {y1} {x2} {y2}\" src=\"..{image_file_name}\">"
                result.append([imagehocr, bbox])
        return result
    except Exception as e:
        print(f"Error processing figures for {imfile}: {e}")
        return []


if __name__ == "__main__":
    input_file = sys.argv[1]
    outputsetname = sys.argv[2]
    lang = sys.argv[3]
    ocr_only = sys.argv[4] if len(sys.argv) > 4 else "True"
    pdf_to_txt(input_file, outputsetname, lang, enable_tables=True, enable_figures=False, enable_equations=False)
