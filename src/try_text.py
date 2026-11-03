import smartintern_ml as ml

text = """
DevSectors is an IT services company dedicated to transforming complex ideas into scalable, high-performance software solutions. The team specializes in modern programming languages and enterprise-grade development, supporting both startups in building MVPs and enterprises in modernizing legacy systems. The company focuses on delivering business value through custom software development, legacy modernization, API integration, and technical audit and rescue services. With expertise in Python, Java, JavaScript/TypeScript, Kotlin, Swift, AWS, Docker, modern web and mobile frameworks, and major cloud platforms, DevSectors operates as an extension of client teams. The company values code excellence, clean and secure engineering practices, and agile, transparent collaboration.

The Software Engineer Intern position at DevSectors is a full-time role available on-site or remotely. The intern will work closely with senior engineers to design, develop, and test software components. Daily responsibilities include writing and reviewing code, contributing to back-end web services, and supporting API and database integration. The intern will also participate in team meetings, assist with troubleshooting and debugging, and help maintain project documentation.

Key Responsibilities
- Assist in designing, developing, and testing software components under senior engineer supervision.
- Write, review, and maintain clean and efficient code for back-end web services.
- Support integration of APIs and databases to ensure seamless functionality.
- Participate actively in team meetings and contribute to project discussions.
- Troubleshoot, debug, and resolve software issues as they arise.
- Help maintain and update documentation related to ongoing projects.
- Collaborate with cross-functional teams to ensure timely delivery of software solutions.

Required Qualifications
- Foundational knowledge of Computer Science concepts, including data structures, algorithms, and software engineering principles.
- Proficiency in programming and Object-Oriented Programming (OOP) for software application development and maintenance.
- Experience or understanding of software development and back-end web development, including server-side logic, APIs, and database interactions.
- Strong problem-solving skills, attention to detail, and the ability to quickly learn new tools and frameworks.
- Familiarity with at least one modern programming language such as Python, Java, or JavaScript.
- Effective written and verbal communication skills, with the ability to work collaboratively in a team environment.
- Currently enrolled in or recently graduated from a degree program in Computer Science, Software Engineering, or a related field.

Preferred Qualifications and Benefits
- Exposure to cloud platforms like AWS and containerization tools such as Docker is advantageous.
- Experience with modern web and mobile frameworks is a plus.
- Opportunity to gain practical experience working alongside experienced professionals in a dynamic, agile environment.
- Access to mentorship and learning opportunities focused on code quality, secure engineering practices, and agile methodologies.
"""

# Answer key: the "Job Skills" line from the posting (NOT shown to the model)
gold = ["database integration", "kotlin", "typescript", "computer science",
        "software engineering", "agile development", "communication", "javascript",
        "java", "python", "programming", "api integration", "debugging", "code review",
        "problem-solving", "algorithms", "data structures", "back-end web development",
        "software development", "object-oriented programming"]

print("Text length:", len(text), "characters")

raw = ml.extract_skills(text)
norm = ml.normalise(raw)
print("\nRAW:", raw)
print("\nNORMALISED:", norm)

gold_n = ml.normalise(gold)
found = [g for g in gold_n if g in norm]
missed = [g for g in gold_n if g not in norm]
extra = [s for s in norm if s not in gold_n]
print(f"\nFOUND {len(found)} of {len(gold_n)} answer-key skills:", found)
print("\nMISSED:", missed)
print("\nEXTRA (not in the answer key, may be fine or junk):", extra)