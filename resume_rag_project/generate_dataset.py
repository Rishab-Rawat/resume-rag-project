"""
generate_dataset.py
Generates a synthetic but realistic dataset of 30+ resumes (as .txt files, standing
in for parsed PDF/DOCX text -- this assignment's Milestone 1 file-loading tools
would normally produce this same plain-text form) and 5+ job descriptions.

Each resume is built from a template so we KNOW the ground-truth skills/years/
role for every candidate. That ground truth is saved to resumes/_ground_truth.json
and is used later in the notebook to measure retrieval accuracy (recall@k) --
something you can't measure honestly without knowing the right answers in advance.
"""
import json
import os
import random

random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "resumes")
os.makedirs(OUT_DIR, exist_ok=True)

FIRST_NAMES = ["James","Maria","David","Priya","Wei","Fatima","John","Elena","Carlos","Aisha",
               "Michael","Sofia","Daniel","Yuki","Omar","Grace","Ahmed","Laura","Kevin","Nina",
               "Robert","Chen","Anjali","Marco","Sarah","Ivan","Leila","Tom","Meera","Jake"]
LAST_NAMES = ["Smith","Garcia","Chen","Patel","Wang","Khan","Doe","Petrova","Rodriguez","Ahmed",
              "Johnson","Rossi","Kim","Tanaka","Hassan","Lee","Ali","Muller","Brown","Ivanova",
              "Taylor","Zhang","Sharma","Bianchi","Connor","Petrov","Hussain","Wilson","Iyer","Park"]

ROLES = {
    "Software Engineer (Backend)": {
        "skills_core": ["Python", "Django", "PostgreSQL", "REST APIs", "Docker"],
        "skills_pool": ["Kubernetes", "AWS", "Redis", "Kafka", "GraphQL", "Microservices",
                         "CI/CD", "Go", "Java", "Celery", "gRPC", "MongoDB"],
        "titles": ["Backend Engineer", "Software Engineer", "Senior Backend Developer"],
    },
    "Machine Learning Engineer": {
        "skills_core": ["Python", "Machine Learning", "PyTorch", "Scikit-learn", "Pandas"],
        "skills_pool": ["TensorFlow", "NLP", "Computer Vision", "MLOps", "AWS SageMaker",
                         "Deep Learning", "Transformers", "LangChain", "Vector Databases",
                         "Feature Engineering", "A/B Testing", "Spark"],
        "titles": ["Machine Learning Engineer", "ML Engineer", "Applied Scientist"],
    },
    "Data Scientist": {
        "skills_core": ["Python", "SQL", "Statistics", "Pandas", "Data Visualization"],
        "skills_pool": ["R", "Tableau", "A/B Testing", "Machine Learning", "scikit-learn",
                         "Hypothesis Testing", "Power BI", "Excel", "Experiment Design", "NumPy"],
        "titles": ["Data Scientist", "Senior Data Scientist", "Data Analyst"],
    },
    "Frontend Engineer": {
        "skills_core": ["JavaScript", "React", "HTML", "CSS", "TypeScript"],
        "skills_pool": ["Redux", "Next.js", "Webpack", "Tailwind CSS", "Vue.js", "Jest",
                         "Accessibility", "GraphQL", "Figma", "Node.js"],
        "titles": ["Frontend Engineer", "UI Engineer", "Senior Frontend Developer"],
    },
    "DevOps / Cloud Engineer": {
        "skills_core": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD"],
        "skills_pool": ["Jenkins", "Ansible", "Linux", "Bash", "Prometheus", "Grafana",
                         "Azure", "GCP", "Helm", "Python"],
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Infrastructure Engineer"],
    },
    "Product Manager": {
        "skills_core": ["Product Strategy", "Roadmapping", "Agile", "Stakeholder Management",
                         "Data Analysis"],
        "skills_pool": ["A/B Testing", "SQL", "User Research", "Jira", "Figma", "Go-to-Market",
                         "Pricing Strategy", "Competitive Analysis"],
        "titles": ["Product Manager", "Senior Product Manager", "Associate Product Manager"],
    },
}

UNIVERSITIES = ["Stanford University", "University of Michigan", "Indian Institute of Technology Delhi",
                "University of Toronto", "Georgia Tech", "UC Berkeley", "National University of Singapore",
                "University of Texas at Austin", "Carnegie Mellon University", "University of Waterloo",
                "MIT", "Purdue University", "University of Washington", "Cornell University",
                "Delhi Technological University"]

DEGREES = ["B.S. in Computer Science", "M.S. in Computer Science", "B.Tech in Computer Science",
           "B.S. in Electrical Engineering", "M.S. in Data Science", "B.A. in Statistics",
           "M.S. in Artificial Intelligence", "B.Tech in Information Technology"]

COMPANIES = ["Acme Corp", "Globex Systems", "Initech", "Umbrella Analytics", "Hooli",
             "Stark Industries Software", "Wayne Digital", "Wonka Data", "Pied Piper",
             "Massive Dynamic", "Cyberdyne Cloud", "Soylent Tech", "Aperture Labs",
             "Tyrell Systems", "Bluth Company Tech"]

CITIES = ["San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Bangalore, India",
          "Toronto, Canada", "London, UK", "Chicago, IL", "Boston, MA", "Remote"]


def make_resume(idx, role_name, role_info, years_exp, seniority_noise=True):
    first = FIRST_NAMES[idx % len(FIRST_NAMES)]
    last = LAST_NAMES[(idx * 7 + 3) % len(LAST_NAMES)]
    name = f"{first} {last}"
    title = random.choice(role_info["titles"])
    city = random.choice(CITIES)
    email = f"{first.lower()}.{last.lower()}{idx}@email.com"
    phone = f"+1-{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(1000,9999)}"

    n_extra = random.randint(3, 6)
    extra_skills = random.sample(role_info["skills_pool"], min(n_extra, len(role_info["skills_pool"])))
    all_skills = role_info["skills_core"] + extra_skills

    n_jobs = 1 if years_exp <= 2 else (2 if years_exp <= 5 else 3)
    remaining_years = years_exp
    experience_entries = []
    for j in range(n_jobs):
        span = max(1, remaining_years // (n_jobs - j)) if (n_jobs - j) > 0 else remaining_years
        span = min(span, remaining_years)
        remaining_years -= span
        end_year = 2026 - sum(e[0] for e in experience_entries)
        start_year = end_year - span
        company = random.choice(COMPANIES)
        job_title = title if j == 0 else random.choice(role_info["titles"])
        bullets = []
        used_skills = random.sample(all_skills, min(3, len(all_skills)))
        bullets.append(
            f"Built and maintained systems using {', '.join(used_skills)}, "
            f"improving performance and reliability for production workloads."
        )
        bullets.append(
            f"Collaborated with cross-functional teams to ship features, reducing "
            f"key metrics turnaround time by {random.randint(10,40)}%."
        )
        if random.random() > 0.5:
            bullets.append(
                f"Mentored {random.randint(1,4)} junior engineers and led code reviews "
                f"to improve overall code quality."
            )
        experience_entries.append((span, company, job_title, start_year, end_year, bullets))

    degree = random.choice(DEGREES)
    university = random.choice(UNIVERSITIES)
    grad_year = 2026 - years_exp - random.randint(0, 1)

    lines = []
    lines.append(name)
    lines.append(f"{title} | {city}")
    lines.append(f"Email: {email} | Phone: {phone}")
    lines.append("")
    lines.append("SUMMARY")
    lines.append(
        f"{title} with {years_exp} years of experience specializing in "
        f"{', '.join(role_info['skills_core'][:3])}. Proven track record of delivering "
        f"high-impact projects in fast-paced environments."
    )
    lines.append("")
    lines.append("SKILLS")
    lines.append(", ".join(all_skills))
    lines.append("")
    lines.append("EXPERIENCE")
    for span, company, job_title, start_year, end_year, bullets in experience_entries:
        lines.append(f"{job_title}, {company} ({start_year}-{end_year})")
        for b in bullets:
            lines.append(f"- {b}")
        lines.append("")
    lines.append("EDUCATION")
    lines.append(f"{degree}, {university}, {grad_year}")
    lines.append("")
    lines.append("CERTIFICATIONS")
    if random.random() > 0.5:
        cert_options = ["AWS Certified Solutions Architect", "Certified Kubernetes Administrator",
                         "PMP", "Google Data Analytics Certificate", "TensorFlow Developer Certificate",
                         "Scrum Master Certified (CSM)"]
        lines.append(random.choice(cert_options))
    else:
        lines.append("None listed")

    text = "\n".join(lines)
    filename = f"{first.lower()}_{last.lower()}_{idx}.txt"

    return filename, text, {
        "candidate_name": name,
        "file": filename,
        "role_category": role_name,
        "years_experience": years_exp,
        "skills": all_skills,
        "education": f"{degree}, {university}, {grad_year}",
    }


def main():
    ground_truth = []
    idx = 0
    role_names = list(ROLES.keys())
    # 6 roles x 6 resumes = 36 resumes, spread across experience levels
    for role_name in role_names:
        role_info = ROLES[role_name]
        for k in range(6):
            years_exp = [1, 2, 4, 6, 8, 10][k]
            filename, text, meta = make_resume(idx, role_name, role_info, years_exp)
            with open(os.path.join(OUT_DIR, filename), "w") as f:
                f.write(text)
            ground_truth.append(meta)
            idx += 1

    with open(os.path.join(OUT_DIR, "_ground_truth.json"), "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Generated {idx} resumes in {OUT_DIR}")

    # ---- Job descriptions ----
    jd_dir = os.path.join(os.path.dirname(__file__), "job_descriptions")
    os.makedirs(jd_dir, exist_ok=True)

    jobs = [
        {
            "id": "jd_backend_senior",
            "title": "Senior Backend Engineer",
            "target_role": "Software Engineer (Backend)",
            "text": (
                "We are hiring a Senior Backend Engineer to design and scale our core "
                "platform services. Requirements: 5+ years of experience with Python and "
                "Django, strong knowledge of PostgreSQL and REST API design, hands-on "
                "experience with Docker and containerized deployments. Experience with "
                "Kubernetes, AWS, and Kafka is a strong plus. You will own backend "
                "architecture decisions and mentor junior engineers."
            ),
            "must_have": {"skills": ["Python", "Django"], "min_years": 5},
        },
        {
            "id": "jd_ml_engineer",
            "title": "Machine Learning Engineer",
            "target_role": "Machine Learning Engineer",
            "text": (
                "Seeking a Machine Learning Engineer to build and deploy ML models at "
                "scale. Must have 4+ years of experience with Python and PyTorch, solid "
                "foundations in machine learning and deep learning, and experience with "
                "MLOps practices for productionizing models. Experience with NLP, "
                "Transformers, or vector databases is highly desirable. You'll work "
                "closely with product and data teams to ship ML-powered features."
            ),
            "must_have": {"skills": ["Python", "Machine Learning"], "min_years": 4},
        },
        {
            "id": "jd_data_scientist",
            "title": "Data Scientist",
            "text": (
                "We're looking for a Data Scientist to drive data-informed decisions "
                "across the company. Requirements: 2+ years experience with SQL and "
                "Python, strong statistics background, experience running and analyzing "
                "A/B tests, and comfort presenting insights via dashboards (Tableau or "
                "Power BI). Experience with machine learning is a bonus."
            ),
            "target_role": "Data Scientist",
            "must_have": {"skills": ["SQL", "Statistics"], "min_years": 2},
        },
        {
            "id": "jd_frontend",
            "title": "Frontend Engineer (React)",
            "target_role": "Frontend Engineer",
            "text": (
                "Join our product team as a Frontend Engineer. You'll build responsive, "
                "accessible web interfaces using React and TypeScript. Requirements: 3+ "
                "years of experience with JavaScript/TypeScript and React, strong CSS "
                "skills, and familiarity with state management (Redux) and testing "
                "(Jest). Experience with Next.js and design tools like Figma is a plus."
            ),
            "must_have": {"skills": ["React", "JavaScript"], "min_years": 3},
        },
        {
            "id": "jd_devops",
            "title": "DevOps / Site Reliability Engineer",
            "target_role": "DevOps / Cloud Engineer",
            "text": (
                "We need a DevOps Engineer to own our cloud infrastructure and CI/CD "
                "pipelines. Requirements: 4+ years of experience with AWS, strong "
                "background in Docker and Kubernetes, infrastructure-as-code experience "
                "with Terraform, and experience building CI/CD pipelines. Experience "
                "with monitoring tools like Prometheus and Grafana preferred."
            ),
            "must_have": {"skills": ["AWS", "Kubernetes"], "min_years": 4},
        },
        {
            "id": "jd_pm",
            "title": "Senior Product Manager",
            "target_role": "Product Manager",
            "text": (
                "Looking for a Senior Product Manager to own our core product roadmap. "
                "Requirements: 6+ years of product management experience, strong track "
                "record of shipping products end-to-end, experience with agile "
                "methodologies, data analysis skills, and excellent stakeholder "
                "management. Experience running A/B tests and working with "
                "engineering/design teams closely is essential."
            ),
            "must_have": {"skills": ["Product Strategy", "Agile"], "min_years": 6},
        },
    ]

    for job in jobs:
        with open(os.path.join(jd_dir, f"{job['id']}.txt"), "w") as f:
            f.write(job["text"])

    with open(os.path.join(jd_dir, "_jobs_meta.json"), "w") as f:
        json.dump(jobs, f, indent=2)

    print(f"Generated {len(jobs)} job descriptions in {jd_dir}")


if __name__ == "__main__":
    main()
