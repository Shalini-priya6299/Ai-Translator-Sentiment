Here's the link for website: https://ai-translator-sentiment.onrender.com

# Multilingual AI Translator
A Flask web app that detects the input language (langdetect), translates it to English (deep-translator), and predicts sentiment using a hybrid of VADER and a TF-IDF + Logistic Regression model (scikit-learn). Frontend: HTML, CSS, JavaScript. Deployed on Render.

## Features
The translator supports a wide range of languages. It automatically processes the input text and provides translated output instantly. It also includes sentiment detection that identifies the emotional tone of a sentence. The interface offers emoji reactions based on sentiment and includes dark and light mode switching for user comfort.

## How It Works
The browser sends text to the /analyze endpoint → language detection → translation → sentiment → JSON response shown with an emoji.

## Project Structure
The project contains the main HTML file, CSS styling, JavaScript logic, and model integration. Buttons, selectors, text areas, and emoji sections are all connected through JavaScript. The code is organized for easy understanding and modification.

## Future Improvements
More languages can be added. The sentiment system can be upgraded. The UI can be expanded with voice input or text-to-speech. The overall speed can be increased with caching and model optimization.

## License
This project is open for learning and improvement. You may modify or use it in your own projects.
