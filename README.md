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

Skill extraction was trained and evaluated on the TECH part of SkillSpan (Zhang et al., NAACL 2022), used under the CC BY 4.0 license. The Skill and Knowledge tags were merged into a single SKILL label.

Skill normalisation was tested on skill-extraction-tech (Decorte et al., 2022), used under the CC BY 4.0 license. Its labels use ESCO v1.1.0.
