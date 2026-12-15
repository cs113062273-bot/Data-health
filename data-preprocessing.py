import os
import zipfile
import fitz  # PyMuPDF for PDF handling
from PIL import Image

# Configuration paths
ZIP_FILE_NAME = "2D-samples.zip"
RAW_DATA_DIR = "./raw-data"
PROCESSED_DIR = "./processed-data"

def extract_zip_to_raw():
    """Finds and extracts the zip file directly into the raw_data folder."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    if os.path.exists(ZIP_FILE_NAME):
        print(f"-> Found '{ZIP_FILE_NAME}', extracting into '{RAW_DATA_DIR}'...")
        with zipfile.ZipFile(ZIP_FILE_NAME, 'r') as zip_ref:
            zip_ref.extractall(RAW_DATA_DIR)
        print("-> Extraction complete!")
    else:
        print(f"-> Note: '{ZIP_FILE_NAME}' not found. Scanning existing '{RAW_DATA_DIR}' folder.")

def convert_pdf_pages_to_jpg(patient_path):
    """
    Step 1: Checks for any PDF files in the patient folder and converts 
    each page into a JPG image so they can be processed uniformly.
    """
    for file_name in os.listdir(patient_path):
        if file_name.lower().endswith('.pdf'):
            pdf_path = os.path.join(patient_path, file_name)
            base_name = os.path.splitext(file_name)[0]
            
            try:
                doc = fitz.open(pdf_path)
                print(f"   -> Converting PDF '{file_name}' ({len(doc)} pages) to JPG...")
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    # High-resolution rendering (zoom matrix 2x)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    
                    # Save each page as a JPG image inside the same patient folder
                    jpg_output_name = f"{base_name}.jpg"
                    jpg_output_path = os.path.join(patient_path, jpg_output_name)
                    pix.save(jpg_output_path)
                    
                doc.close()
                # Optional: Remove the original PDF after successful conversion if desired
                # os.remove(pdf_path)
                
            except Exception as e:
                print(f"   -> Error converting PDF {file_name}: {e}")

def preprocess_images(target_size=(512, 512)):
    """
    Step 2: Scans all patient folders, processes PDFs into JPGs first, 
    then applies grayscale conversion and resizing to all JPG images.
    """
    if not os.path.exists(RAW_DATA_DIR):
        print(f"-> Error: Directory '{RAW_DATA_DIR}' does not exist.")
        return

    patient_count = 0
    
    for patient_id in os.listdir(RAW_DATA_DIR):
        patient_path = os.path.join(RAW_DATA_DIR, patient_id)
        
        if os.path.isdir(patient_path):
            print(f"\nProcessing patient folder: {patient_id}")
            
            # Step 1: Ensure any PDFs are converted to JPGs first
            convert_pdf_pages_to_jpg(patient_path)
            
            # Create corresponding processed output directory
            output_patient_path = os.path.join(PROCESSED_DIR, patient_id)
            os.makedirs(output_patient_path, exist_ok=True)
            
            images_processed = 0
            
            # Step 2: Loop through all JPG/PNG images and standardize them
            for file_name in os.listdir(patient_path):
                if file_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.bmp')):
                    input_file = os.path.join(patient_path, file_name)
                    output_file = os.path.join(output_patient_path, file_name)
                    
                    try:
                        with Image.open(input_file) as img:
                            # Convert to grayscale ('L') and resize with high-quality Lanczos resampling
                            img_gray = img.convert("L")
                            img_resized = img_gray.resize(target_size, Image.Resampling.LANCZOS)
                            img_resized.save(output_file)
                            images_processed += 1
                    except Exception as e:
                        print(f"   -> Failed to process image {file_name}: {e}")
            
            if images_processed > 0:
                print(f"   -> Successfully standardized {images_processed} images for: {patient_id}")
                patient_count += 1

    print(f"\nPipeline finished! Preprocessed data for {patient_count} patients saved in '{PROCESSED_DIR}'.")

if __name__ == "__main__":
    extract_zip_to_raw()
    preprocess_images()