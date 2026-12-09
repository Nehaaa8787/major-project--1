# ==========================================
# COTTONSENSE - DISEASE RECOMMENDATION ENGINE
# ==========================================

DISEASE_RECOMMENDATIONS = {

    "Alternaria Leaf Spot": {

        "solutions": [
            "Remove severely infected leaves and crop debris where appropriate.",
            "Maintain proper spacing and field sanitation.",
            "Monitor the crop regularly for circular brown lesions and dark concentric rings.",
            "Consider recommended biological or fungicidal management practices based on disease severity."
        ],

        "prevention": [
            "Use healthy and disease-free seeds.",
            "Avoid excessive moisture and prolonged leaf wetness.",
            "Maintain appropriate crop spacing for air circulation.",
            "Remove infected crop residues after harvest.",
            "Monitor plants regularly, particularly during favourable conditions for fungal development."
        ],

        "karnataka": [
            "Alternaria leaf spot is an important cotton foliar disease reported in Karnataka.",
            "Maintain field sanitation and monitor disease development regularly.",
            "Follow locally recommended integrated disease management practices."
        ],

        "dharwad": [
            "For Dharwad, consult the ICAR-CICR cotton disease management guidance, which includes integrated management practices developed for the Dharwad region."
        ],

        "source": [
            "ICAR-CICR: Diseases and Disorders of Cotton",
            "TNAU Agritech Portal: Cotton Foliar Diseases"
        ]
    },


    "Powdery Mildew": {

        "solutions": [
            "Monitor white powder-like fungal growth on leaf surfaces.",
            "Remove severely affected plant material where appropriate.",
            "Maintain proper crop spacing and air circulation.",
            "Use locally recommended fungicidal management only when necessary."
        ],

        "prevention": [
            "Use healthy planting material.",
            "Avoid excessive nitrogen application.",
            "Monitor lower and upper leaf surfaces regularly.",
            "Maintain suitable field sanitation.",
            "Follow local agricultural advisories during favourable disease conditions."
        ],

        "karnataka": [
            "Monitor cotton fields for powdery or greyish fungal growth.",
            "Maintain suitable crop aeration and avoid excessive vegetative growth.",
            "Seek local agricultural guidance if disease incidence increases."
        ],

        "dharwad": [],

        "source": [
            "ICAR-CICR: Cotton Disease Management",
            "University agricultural extension recommendations"
        ]
    },


    "Verticillium Wilt": {

        "solutions": [
            "Identify affected plants showing wilting, yellowing and vascular discoloration.",
            "Remove severely affected plants where appropriate.",
            "Maintain field hygiene and manage infected crop residues.",
            "Use suitable resistant or tolerant cotton varieties where available.",
            "Consult an agricultural expert before applying any soil treatment."
        ],

        "prevention": [
            "Use healthy and disease-free seeds.",
            "Select suitable varieties recommended for the region.",
            "Practice crop rotation with suitable non-host crops.",
            "Maintain soil health and balanced crop nutrition.",
            "Avoid movement of contaminated soil between fields."
        ],

        "karnataka": [
            "Use suitable varieties and maintain field sanitation.",
            "Monitor wilt symptoms and seek confirmation because several cotton disorders can cause similar symptoms."
        ],

        "dharwad": [],

        "source": [
            "ICAR-CICR: Cotton Disease Management",
            "Agricultural university extension guidance"
        ]
    },


    "bacterial_blight": {

        "solutions": [
            "Use healthy and disease-free seeds.",
            "Remove severely infected plant material where appropriate.",
            "Maintain field sanitation.",
            "Use resistant varieties where available.",
            "Seek local agricultural advice for suitable bacterial disease management."
        ],

        "prevention": [
            "Use certified and healthy seeds.",
            "Prefer resistant varieties recommended for the region.",
            "Avoid unnecessary movement of infected crop debris.",
            "Maintain field hygiene.",
            "Monitor angular water-soaked leaf spots and vein-associated lesions."
        ],

        "karnataka": [
            "Bacterial blight is a recognised cotton disease in India.",
            "Use healthy seeds and locally recommended resistant varieties.",
            "Follow integrated disease management practices recommended by agricultural extension authorities."
        ],

        "dharwad": [
            "The ICAR-CICR cotton disease field guide includes Dharwad-region integrated management guidance for fungal and bacterial leaf spots."
        ],

        "source": [
            "ICAR-CICR: Diseases and Disorders of Cotton",
            "Karnataka Package of Practices for Cotton"
        ]
    },


    "curl_virus": {

        "solutions": [
            "Monitor whitefly populations because whiteflies transmit cotton leaf curl virus.",
            "Remove severely infected plants where locally recommended.",
            "Manage whitefly populations through integrated pest management.",
            "Use suitable resistant or tolerant varieties where available.",
            "Seek advice from a local agricultural expert if symptoms spread."
        ],

        "prevention": [
            "Monitor whiteflies regularly.",
            "Remove weed hosts and maintain field sanitation.",
            "Use recommended resistant or tolerant varieties.",
            "Avoid unnecessary use of broad-spectrum insecticides.",
            "Follow integrated pest management recommendations."
        ],

        "karnataka": [
            "Monitor whitefly populations and cotton plants regularly.",
            "Use integrated pest management and locally suitable varieties.",
            "Confirm the disease diagnosis before undertaking control measures."
        ],

        "dharwad": [],

        "source": [
            "ICAR-CICR: Cotton Disease Management",
            "National Institute of Plant Health Management: Cotton IPM Package"
        ]
    },


    "fussarium_wilt": {

        "solutions": [
            "Remove severely affected plants and infected crop debris where appropriate.",
            "Maintain field sanitation.",
            "Use suitable resistant or tolerant varieties where available.",
            "Consider biological management options recommended by agricultural experts.",
            "Maintain healthy soil conditions."
        ],

        "prevention": [
            "Use healthy and disease-free seeds.",
            "Consider seed treatment with recommended biological agents.",
            "Practice suitable crop rotation.",
            "Remove infected plant debris after harvest.",
            "Avoid movement of contaminated soil between fields."
        ],

        "karnataka": [
            "Maintain field hygiene and use suitable resistant varieties where available.",
            "Consider locally recommended biological management practices.",
            "Monitor plants for yellowing, wilting and vascular browning."
        ],

        "dharwad": [],

        "source": [
            "TNAU Agritech Portal: Cotton Wilt Management",
            "ICAR-CICR: Cotton Disease Management"
        ]
    },


    "healthy": {

        "solutions": [
            "No visible disease symptoms were identified by the model.",
            "Continue regular crop monitoring.",
            "Maintain balanced crop nutrition and appropriate irrigation.",
            "Monitor for new symptoms throughout the growing season."
        ],

        "prevention": [
            "Use healthy and certified seeds.",
            "Maintain field sanitation.",
            "Monitor pests and diseases regularly.",
            "Follow suitable irrigation and nutrient management practices.",
            "Follow agricultural advisories for the local region."
        ],

        "karnataka": [
            "Continue regular monitoring of cotton crops.",
            "Follow Karnataka agricultural advisories and locally recommended crop management practices."
        ],

        "dharwad": [],

        "source": [
            "Karnataka Package of Practices for Cotton",
            "ICAR-CICR Cotton Cultivation Guidance"
        ]
    }

}


# ==========================================
# LOCATION INFORMATION
# ==========================================

KARNATAKA_DISTRICTS = [

    "Bagalkot",
    "Ballari",
    "Belagavi",
    "Bengaluru",
    "Bengaluru Rural",
    "Bidar",
    "Chamarajanagar",
    "Chikkaballapur",
    "Chikkamagaluru",
    "Chitradurga",
    "Dakshina Kannada",
    "Davanagere",
    "Dharwad",
    "Gadag",
    "Hassan",
    "Haveri",
    "Kalaburagi",
    "Kodagu",
    "Kolar",
    "Koppal",
    "Mandya",
    "Mysuru",
    "Raichur",
    "Ramanagara",
    "Shivamogga",
    "Tumakuru",
    "Udupi",
    "Uttara Kannada",
    "Vijayapura",
    "Yadgir"
]


def identify_region(address):

    address_lower = str(address or "").lower()

    state = "Unknown"
    district = "Not identified"

    if "karnataka" in address_lower:

        state = "Karnataka"

        # Check longer district names first
        districts = sorted(
            KARNATAKA_DISTRICTS,
            key=len,
            reverse=True
        )

        for name in districts:

            if name.lower() in address_lower:

                district = name
                break

    return {
        "state": state,
        "district": district
    }


# ==========================================
# GENERATE RECOMMENDATIONS
# ==========================================

def get_recommendations(prediction, address):

    prediction = str(prediction).strip()

    normalized_prediction = (
        prediction.replace("_", " ").casefold()
    )

    disease_key = None

    for key in DISEASE_RECOMMENDATIONS:

        if key.replace("_", " ").casefold() == normalized_prediction:

            disease_key = key

            break

    if disease_key is None:

        raise ValueError(
            "No recommendations available for this disease."
        )

    disease = DISEASE_RECOMMENDATIONS[disease_key]

    region = identify_region(address)

    regional_advice = []

    if region["state"] == "Karnataka":

        regional_advice.extend(disease["karnataka"])

        if region["district"] == "Dharwad":

            regional_advice.extend(disease["dharwad"])

    else:

        regional_advice.append(
            "Region-specific recommendations are not currently available. "
            "Please consult your nearest Krishi Vigyan Kendra."
        )

    return {

        "disease": disease_key,

        "solutions": disease["solutions"],

        "preventive_measures": disease["prevention"],

        "location": region,

        "regional_recommendations": regional_advice,

        "sources": disease["source"]

    }