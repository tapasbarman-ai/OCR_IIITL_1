import streamlit as st
import os
import zipfile
import tempfile
from bs4 import BeautifulSoup
import base64


def find_directory(root_path, target_name):
    """Recursively search for a directory with the given name."""
    for root, dirs, files in os.walk(root_path):
        if target_name in dirs:
            return os.path.join(root, target_name)
    return None


def list_directory_structure(path, max_depth=3, current_depth=0):
    """Print directory structure for debugging."""
    items = []
    if current_depth >= max_depth:
        return items

    try:
        for item in sorted(os.listdir(path)):
            item_path = os.path.join(path, item)
            indent = "  " * current_depth
            if os.path.isdir(item_path):
                items.append(f"{indent}{item}/")
                items.extend(list_directory_structure(item_path, max_depth, current_depth + 1))
            else:
                items.append(f"{indent}{item}")
    except PermissionError:
        items.append(f"{indent}[Permission Denied]")

    return items


# Streamlit app title
st.title("Visualize LPO Tool OCR Output")
# st.image("resources/iitb-bhashini-logo.png", use_column_width=True)

# File uploader
uploaded_file = st.file_uploader("Upload a ZIP file containing 'Images' and 'CorrectorOutput' directories", type="zip")

if uploaded_file:
    outputsetname = uploaded_file.name[:-4]

    with tempfile.TemporaryDirectory() as temp_dir:
        # Save and extract uploaded file
        zip_path = os.path.join(temp_dir, "uploaded.zip")
        with open(zip_path, "wb") as f:
            f.write(uploaded_file.read())

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(temp_dir)

        # Try multiple possible directory structures
        possible_paths = [
            # Original structure
            {
                'images': os.path.join(temp_dir, f"data/output/{outputsetname}/Images"),
                'html': os.path.join(temp_dir, f"data/output/{outputsetname}/CorrectorOutput"),
                'cropped': os.path.join(temp_dir, f"data/output/{outputsetname}/Cropped_Images")
            },
            # Direct structure
            {
                'images': os.path.join(temp_dir, "Images"),
                'html': os.path.join(temp_dir, "CorrectorOutput"),
                'cropped': os.path.join(temp_dir, "Cropped_Images")
            },
            # Output folder structure
            {
                'images': os.path.join(temp_dir, f"{outputsetname}/Images"),
                'html': os.path.join(temp_dir, f"{outputsetname}/CorrectorOutput"),
                'cropped': os.path.join(temp_dir, f"{outputsetname}/Cropped_Images")
            }
        ]

        # Try to find directories using search
        images_dir = find_directory(temp_dir, "Images")
        html_dir = find_directory(temp_dir, "CorrectorOutput")
        cropped_images_dir = find_directory(temp_dir, "Cropped_Images")

        # If not found by search, try the predefined paths
        found_structure = None
        if not (images_dir and html_dir):
            for i, paths in enumerate(possible_paths):
                if os.path.exists(paths['images']) and os.path.exists(paths['html']):
                    images_dir = paths['images']
                    html_dir = paths['html']
                    cropped_images_dir = paths['cropped'] if os.path.exists(paths['cropped']) else None
                    found_structure = i
                    break

        # Check if required folders exist
        if not images_dir or not os.path.exists(images_dir):
            st.error("The 'Images' directory is missing in the ZIP file.")
            st.markdown("**Expected directory names:** `Images`, `images`, or similar")
        elif not html_dir or not os.path.exists(html_dir):
            st.error("The 'CorrectorOutput' directory is missing in the ZIP file.")
            st.markdown("**Expected directory names:** `CorrectorOutput`, `correctoroutput`, or similar")
        else:
            st.success("Successfully loaded directories!")

            # Get file lists
            html_files = {}
            image_files = {}

            try:
                html_files = {
                    os.path.splitext(f)[0]: os.path.join(html_dir, f)
                    for f in os.listdir(html_dir) if f.endswith(".html")
                }
                image_files = {
                    os.path.splitext(f)[0]: os.path.join(images_dir, f)
                    for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
                }
            except Exception as e:
                st.error(f"Error reading directory contents: {e}")

            common_keys = sorted(set(html_files.keys()) & set(image_files.keys()))

            if not common_keys:
                st.warning("No matching HTML and image files found based on common names.")

                # Show available files for debugging
                st.markdown("### Available Files:")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**HTML files:**")
                    if html_files:
                        for name in sorted(html_files.keys()):
                            st.text(f"  {name}.html")
                    else:
                        st.text("  None found")

                with col2:
                    st.markdown("**Image files:**")
                    if image_files:
                        for name in sorted(image_files.keys()):
                            st.text(f"  {name}.*")
                    else:
                        st.text("  None found")
            else:
                selected_page = st.selectbox("Select a page:", common_keys)

                if selected_page:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown(f"### Image: {selected_page}")
                        try:
                            st.image(image_files[selected_page], use_column_width=True)
                        except Exception as e:
                            st.error(f"Error loading image: {e}")

                    with col2:
                        st.markdown(f"### HTML: {selected_page}")
                        try:
                            with open(html_files[selected_page], "r", encoding="utf-8", errors="ignore") as file:
                                html_content = file.read()

                            soup = BeautifulSoup(html_content, "html.parser")

                            # Process images in HTML if cropped images directory exists
                            if cropped_images_dir and os.path.exists(cropped_images_dir):
                                for img_tag in soup.find_all("img"):
                                    src = img_tag.get("src", "")
                                    img_file = src.split('/')[-1]
                                    img_file_path = os.path.join(cropped_images_dir, img_file)

                                    if os.path.exists(img_file_path):
                                        with open(img_file_path, "rb") as img_file_handle:
                                            img_base64 = base64.b64encode(img_file_handle.read()).decode("utf-8")
                                            ext = os.path.splitext(img_file_path)[1][1:].lower()  # 'png', 'jpg', etc.
                                            # Handle jpeg/jpg extension
                                            if ext == 'jpg':
                                                ext = 'jpeg'
                                            img_tag["src"] = f"data:image/{ext};base64,{img_base64}"
                                    else:
                                        img_tag.decompose()  # remove broken <img> tag

                            st.components.v1.html(str(soup), height=750, scrolling=True)
                        except Exception as e:
                            st.error(f"Failed to load HTML: {e}")
                            # Show the raw HTML content as fallback
                            with st.expander("Show raw HTML content"):
                                try:
                                    with open(html_files[selected_page], "r", encoding="utf-8",
                                              errors="ignore") as file:
                                        raw_content = file.read()
                                    st.code(raw_content[:2000] + "..." if len(raw_content) > 2000 else raw_content,
                                            language="html")
                                except Exception as e2:
                                    st.error(f"Could not read file: {e2}")