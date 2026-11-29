# React login page

## Run it
```bash
npm install
npm run dev
```
Open the URL Vite prints (usually http://localhost:5173).

Demo login: `demo@northwind.com` / `password123`

## Structure
```
react-login/
├── index.html
├── package.json
├── vite.config.js
└── src/
    ├── main.jsx                  entry point
    ├── App.jsx                   switches between login and welcome screen
    ├── components/
    │   ├── LoginPage.jsx         page layout
    │   ├── LoginForm.jsx         form logic and state
    │   ├── InputField.jsx        reusable input (label, error, show/hide password)
    │   └── Welcome.jsx           screen shown after login
    ├── services/authService.js   fake login; swap in your real API
    ├── utils/validators.js       email and password checks
    └── styles/                   one CSS file per component + global index.css
```
