import json
import os

with open('summary.json') as f:
    summary = json.load(f)

locations = summary['sample_locations']
columns = summary['columns']

# Target
columns.remove("Price")
# Numeric
numeric = ["Area", "No. of Bedrooms"]
columns.remove("Area")
columns.remove("No. of Bedrooms")
# Categorical
categorical = ["Location"]
columns.remove("Location")
# The rest are boolean flags, almost 35 of them.
booleans = columns

# generate options
loc_options = '\n'.join([f'                            <option value="{loc}">{loc}</option>' for loc in locations])

# generate toggles
toggles_js = ",\n".join([f"                            {{ id: '{col}', label: '{col}' }}" for col in booleans])

html = f"""<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RoomHive | Predictive Intelligence</title>
    <!-- Use the newly created main css file -->
    <link rel="stylesheet" href="{{{{ url_for('static', filename='css/main.css') }}}}">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>

<body>
    <!-- Animated background mesh -->
    <div class="bg-mesh"></div>

    <nav class="navbar">
        <a href="#" class="brand-logo">
            <i class="fa-solid fa-house-signal"></i> RoomHive AI
        </a>
    </nav>

    <main class="main-content">
        <div class="prediction-card">
            <div class="header-text">
                <h1>Predict House Prices in Tamil Nadu (Chennai)</h1>
                <p>Enter the property specifications below to receive an advanced machine learning valuation.</p>
            </div>

            <form action="{{{{ url_for('predict')}}}}" method="post">

                <h2 class="section-title"><i class="fa-solid fa-map-location-dot"></i> Core Property Details</h2>
                <div class="form-grid">
                    <!-- Location -->
                    <div class="input-wrapper">
                        <label for="Location">Location (Area)</label>
                        <select name="Location" id="Location" required>
                            <option value="" disabled selected>Choose Location</option>
{loc_options}
                        </select>
                    </div>

                    <!-- Area -->
                    <div class="input-wrapper">
                        <label for="Area">Area (Sq.Ft)</label>
                        <input type="number" name="Area" id="Area" placeholder="e.g 1500" min="100" required>
                    </div>

                    <!-- Bedrooms -->
                    <div class="input-wrapper">
                        <label for="No. of Bedrooms">Number of Bedrooms (BHK)</label>
                        <input type="number" name="No. of Bedrooms" id="No. of Bedrooms" placeholder="e.g 2" min="1" max="10" required>
                    </div>
                </div>

                <div class="features-label mt-2"><i class="fa-solid fa-location-crosshairs"></i> Property Amenities & Advantages
                </div>
                <div class="toggle-grid">
                    <!-- Dynamic Generation of Toggles -->
                    <script>
                        const toggles = [
{toggles_js}
                        ];

                        toggles.forEach(t => {{
                            document.write(`
                            <div class="toggle-wrapper">
                                <label class="toggle-container">
                                    <input type="hidden" name="${{t.id}}" id="${{t.id}}_hidden" value="0">
                                    <input type="checkbox" onchange="document.getElementById('${{t.id}}_hidden').value = this.checked ? '1' : '0';">
                                    <span class="slider"></span>
                                </label>
                                <span class="toggle-label">${{t.label}}</span>
                            </div>
                            `);
                        }});
                    </script>
                </div>

                <!-- Submit Button -->
                <button type="submit" class="submit-btn mt-3">
                    <i class="fa-solid fa-wand-magic-sparkles"></i> Predict Value
                </button>
            </form>

            <!-- Result Field -->
            {{% if prediction_text %}}
            <div class="result-box">
                <h3>{{{{ prediction_text }}}}</h3>
            </div>
            {{% endif %}}

        </div>
    </main>

    <footer>
        <div class="social-links">
            <a href="#"><i class="fa-brands fa-facebook"></i></a>
            <a href="#"><i class="fa-brands fa-twitter"></i></a>
            <a href="#"><i class="fa-brands fa-linkedin"></i></a>
            <a href="#"><i class="fa-brands fa-instagram"></i></a>
        </div>
        <div class="copyright">
            Copyright © RoomHive | Designed with AI
        </div>
    </footer>
</body>

</html>
"""

with open('templates/index.html', 'w') as f:
    f.write(html)

print("Updated index.html successfully.")
