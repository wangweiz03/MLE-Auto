import pandas as pd 

def proportion(csv_name):
    r = pd.read_csv(csv_name)["Modality"]
    return pd.DataFrame({
    "csv_name": csv_name, 
    "all": len(r), 
    **{typ: (len(r[r==typ]), len(r[r==typ])/len(r)) for typ in set(r)}
    })

# proportion("category.csv").to_csv("modality.csv")

def audio(csv_name="category.csv"):
    # Load the data
    df = pd.read_csv(csv_name)
    
    is_audio = df["Modality"].str.strip() == "Image"
    
    aud_slugs = df.loc[is_audio, "Slug"]
    
    # 3. Write to file
    with open("image.txt", "w") as file:
        for s in aud_slugs:
            # Added \n so they don't all end up on one giant line
            file.write(f"{s}\n")
            
audio()