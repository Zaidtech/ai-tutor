import streamlit as st
import json
import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, List, Any
import requests
from datetime import timedelta
from huggingface_hub import InferenceClient

# Page title
st.set_page_config(
    page_title="TutorAI - Your AI-Powered Virtual Tutor",
    layout="wide"
)

# In-memory storage
def init_session_state():
    if 'current_skill' not in st.session_state:
        st.session_state.current_skill = ""
    if 'daily_time' not in st.session_state:
        st.session_state.daily_time = 30
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    if 'roadmap' not in st.session_state:
        st.session_state.roadmap = {}
    if 'llm_backend' not in st.session_state:
        st.session_state.llm_backend = "Hugging Face"
    if 'llm_config' not in st.session_state:
        st.session_state.llm_config = {}

    # In-memory JSON storage
    if 'user_progress' not in st.session_state:
        st.session_state.user_progress = {}
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = {}
    if 'learning_roadmaps' not in st.session_state:
        st.session_state.learning_roadmaps = {}
    if 'study_materials' not in st.session_state:
        st.session_state.study_materials = {}

class LLMInterface:
    """LLM-agnostic interface for different AI backends"""

    def __init__(self, backend_type: str, config: Dict):
        self.backend_type = backend_type
        self.config = config

    def call_llm(self, prompt: str, system_prompt: str = None, max_tokens: int = 1800) -> str:
        """Call LLM based on backend type"""
        try:
            if self.backend_type == "OpenAI":
                return self._call_openai(prompt, system_prompt, max_tokens)
            elif self.backend_type == "Anthropic Claude":
                return self._call_anthropic(prompt, system_prompt, max_tokens)
            elif self.backend_type == "Ollama (Local)":
                return self._call_ollama(prompt, system_prompt, max_tokens)
            elif self.backend_type == "Hugging Face":
                return self._call_huggingface(prompt, system_prompt, max_tokens)
            else:
                return self._mock_response(prompt, system_prompt)
        except Exception as e:
            return f"Error calling {self.backend_type}: {str(e)}"

    # Not yet tested
    def _call_openai(self, prompt: str, system_prompt: str, max_tokens: int) -> str:
        """OpenAI API call"""
        import openai
        openai.api_key = self.config.get('api_key')

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = openai.ChatCompletion.create(
            model=self.config.get('model', 'gpt-3.5-turbo'),
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0
        )
        return response.choices[0].message.content

    # Not yet tested
    def _call_anthropic(self, prompt: str, system_prompt: str, max_tokens: int) -> str:
        """Anthropic Claude API call"""
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.config.get('api_key'),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        full_prompt = f"{system_prompt}\n\nHuman: {prompt}\n\nAssistant:" if system_prompt else f"Human: {prompt}\n\nAssistant:"

        data = {
            "model": self.config.get('model', 'claude-3.5-sonnet'),
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": full_prompt}],
            "temperature": 0.0
        }

        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()['content'][0]['text']


    # Not yet tested
    def _call_ollama(self, prompt: str, system_prompt: str, max_tokens: int) -> str:
        """Ollama local API call"""
        #TODO this needs to be changes in case the ollama is not in the current notebook environment.
        url = f"{self.config.get('base_url', 'http://localhost:11434')}/api/generate"

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        data = {
            "model": self.config.get('model', 'llama2'),
            "prompt": full_prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.0}
        }

        response = requests.post(url, json=data)
        response.raise_for_status()
        return response.json()['response']

    from huggingface_hub import InferenceClient


    # Tested using the Qwen 2.5-7b model
    def _call_huggingface(self, prompt: str, system_prompt: str, max_tokens: int) -> str:
        """Hugging Face API call using huggingface_hub InferenceClient."""
        try:
            client = InferenceClient(
                api_key=self.config.get("api_key"),
                model=self.config.get("model")
            )

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            response = client.chat.completions.create(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0
            )
            return response.choices[0].message.content

        except Exception as e:
            return f"Error calling Hugging Face: {str(e)}"


    def _mock_response(self, prompt: str, system_prompt: str) -> str:
        """Mock response for demo purposes"""
        return f"[Demo Mode] This is a simulated AI response for your prompt about: {prompt[:50]}... (System prompt: {system_prompt[:50] if system_prompt else 'None'}...)"

def get_llm_interface() -> LLMInterface:
    """Get configured LLM interface"""
    return LLMInterface(st.session_state.llm_backend, st.session_state.llm_config)

def estimate_learning_parameters(skill: str) -> Dict:
    """Let LLM estimate learning parameters for any skill"""
    llm = get_llm_interface()

    system_prompt = """You are an expert learning advisor. Analyze the given skill and provide learning estimates.
    Return your response in this exact JSON format:
    {
        "estimated_hours": 40,
        "difficulty_level": "intermediate",
        "prerequisites": ["basic computer skills"],
        "learning_style": "hands-on practice",
        "key_topics": ["topic1", "topic2", "topic3"]
    }
    Only return the JSON, no additional text."""

    prompt = f"""Analyze the skill "{skill}" and provide comprehensive learning parameters.
    Consider factors like complexity, prerequisite knowledge, and typical learning curves.
    Estimate total hours needed for a beginner to reach competency."""

    response = llm.call_llm(prompt, system_prompt, 800)

    try:
        params = json.loads(response.strip())
        params = {
            "estimated_hours": params.get("estimated_hours", 40),
            "difficulty_level": params.get("difficulty_level", "intermediate"),
            "prerequisites": params.get("prerequisites", ["basic knowledge"]),
            "learning_style": params.get("learning_style", "structured learning"),
            "key_topics": params.get("key_topics", ["fundamentals", "practice", "application"])
        }
        return params
    except json.JSONDecodeError:
        st.warning(f"AI did not return valid JSON for learning parameters. Using default values. Response: {response}")
        return {
            "estimated_hours": 40,
            "difficulty_level": "intermediate",
            "prerequisites": ["basic knowledge"],
            "learning_style": "structured learning",
            "key_topics": ["fundamentals", "practice", "application"]
        }
    except Exception as e:
        st.error(f"An unexpected error occurred while parsing AI response: {e}. Using default values.")
        return {
            "estimated_hours": 40,
            "difficulty_level": "intermediate",
            "prerequisites": ["basic knowledge"],
            "learning_style": "structured learning",
            "key_topics": ["fundamentals", "practice", "application"]
        }


def generate_learning_roadmap(skill: str, daily_minutes: int) -> Dict:
    """LLM to generate a comprehensive learning roadmap"""
    #If not skill present return
    if not skill:
        return {}

    llm = get_llm_interface()
    params = estimate_learning_parameters(skill)
    total_hours = params.get("estimated_hours", 40)
    daily_hours = daily_minutes / 60
    total_days = max(1, int(total_hours / daily_hours)) if daily_hours > 0 else 30

    system_prompt = f"""You are TutorAI, an expert learning designer. Create a detailed {total_days}-day learning roadmap for "{skill}".

    Learning Parameters:
    - Total estimated hours: {total_hours}
    - Daily study time: {daily_minutes} minutes
    - Difficulty level: {params.get('difficulty_level', 'intermediate')}
    - Prerequisites: {params.get('prerequisites', [])}

    Create a day-by-day breakdown that is:
    1. Progressive and logical
    2. Appropriate for the time allocation
    3. Includes practice and review sessions
    4. Has clear milestones and assessments

    Format each day as: "Day X: Topic Name - Brief description of what will be learned"
    Include weekly reviews and practical projects. Ensure the roadmap covers approximately {total_days} days based on the estimated hours and daily time.
    """

    prompt = f"""Create a comprehensive learning roadmap for "{skill}".

    Requirements:
    - Break down into daily lessons appropriate for {daily_minutes} minutes per day.
    - The roadmap should span approximately {total_days} days.
    - Include theory, practice, and review sessions.
    - Add milestone projects and assessments.
    - Ensure progressive difficulty.
    - Include real-world applications.

    Provide the roadmap as a clear day-by-day structure, starting from Day 1 up to Day {total_days}.
    """

    roadmap_text = llm.call_llm(prompt, system_prompt, 1500)

    roadmap = {
        "skill": skill,
        "total_days": total_days,
        "total_hours": total_hours,
        "daily_minutes": daily_minutes,
        "difficulty_level": params.get("difficulty_level", "intermediate"),
        "prerequisites": params.get("prerequisites", []),
        "key_topics": params.get("key_topics", []),
        "roadmap_text": roadmap_text,
        "created_date": datetime.datetime.now().isoformat(),
        "completion_date": (datetime.datetime.now() + timedelta(days=total_days)).strftime("%Y-%m-%d")
    }

    st.session_state.learning_roadmaps[skill] = roadmap
    return roadmap

def generate_study_material(skill: str, day: int, daily_minutes: int) -> str:
    """Let LLM generate personalized study material for a specific day"""
    llm = get_llm_interface()

    roadmap = st.session_state.learning_roadmaps.get(skill, {})
    total_days = roadmap.get('total_days', 0)

    system_prompt = f"""You are TutorAI, an expert educator specializing in "{skill}".

    Context:
    - This is Day {day} of a {total_days}-day learning journey for "{skill}".
    - Student has {daily_minutes} minutes for today's session.
    - Difficulty level: {roadmap.get('difficulty_level', 'intermediate')}.
    - The roadmap for this skill is: {roadmap.get('roadmap_text', 'No specific roadmap available.')}. Focus the material for Day {day} based on this roadmap.

    Create comprehensive study material that includes:
    1. Clear learning objectives for today.
    2. Core concepts with explanations.
    3. Practical examples and demonstrations.
    4. Hands-on exercises appropriate for the time limit.
    5. Quick knowledge check (3-5 questions).
    6. Summary and next steps, connecting to the overall roadmap.

    Make it engaging, practical, and perfectly timed for the available study duration.
    """

    prompt = f"""Create detailed study material for Day {day} of learning "{skill}".

    Requirements:
    - Fit within {daily_minutes} minutes of study time.
    - Align with the topic(s) planned for Day {day} in the learning roadmap.
    - Include theoretical concepts with practical examples.
    - Provide exercises that can be completed within the timeframe.
    - Include a mini-assessment to check understanding.
    - Connect to previous learning and preview next steps according to the roadmap.
    - Make it interactive and engaging.

    Structure the content clearly with headings and bullet points for easy following.
    """

    material = llm.call_llm(prompt, system_prompt, 1500)

    if skill not in st.session_state.study_materials:
        st.session_state.study_materials[skill] = {}
    st.session_state.study_materials[skill][day] = {
        "content": material,
        "generated_date": datetime.datetime.now().isoformat()
    }

    return material

def save_progress(skill: str, day: int, daily_time: int, total_days: int):
    """Save user progress in memory as JSON"""
    if skill not in st.session_state.user_progress:
        st.session_state.user_progress[skill] = {}

    st.session_state.user_progress[skill][str(day)] = {
        "completed": True,
        "completion_date": datetime.datetime.now().isoformat(),
        "daily_time": daily_time,
        "total_days": total_days
    }

def get_progress(skill: str) -> Dict:
    """Get user progress for a skill from memory"""
    if skill not in st.session_state.user_progress:
        return {"completed_days": 0, "total_days": 0, "completion_percentage": 0, "streak": 0, "records": []}

    progress_data = st.session_state.user_progress[skill]
    completed_days = len([day for day, data in progress_data.items() if data.get("completed", False)])

    total_days = 0
    if progress_data:
        total_days = list(progress_data.values())[0].get("total_days", 0)
    elif skill in st.session_state.learning_roadmaps:
         total_days = st.session_state.learning_roadmaps[skill].get("total_days", 0)


    completion_percentage = (completed_days / total_days * 100) if total_days > 0 else 0

    # Calculate streak
    streak = 0
    # Get sorted list of completed days as integers
    completed_days_list = sorted([int(day) for day, data in progress_data.items() if data.get("completed", False)])

    if completed_days_list:
        last_completed_day = completed_days_list[-1]
        streak = 1
        for i in range(len(completed_days_list) - 2, -1, -1):
            # Check if the current day is the previous day minus 1
            if completed_days_list[i] == last_completed_day - (len(completed_days_list) - 1 - i):
                 streak += 1
            else:
                break

    # For Visualization
    records = []
    # Include all days up to the max day recorded in progress or total_days if roadmap exists
    max_day_recorded = max([int(day) for day in progress_data.keys()] + [total_days]) if progress_data or total_days > 0 else 0

    for day in range(1, max_day_recorded + 1):
         day_str = str(day)
         if day_str in progress_data:
             records.append({
                 "day": day,
                 "completed": progress_data[day_str].get("completed", False),
                 "completion_date": progress_data[day_str].get("completion_date", ""),
                 "daily_time": progress_data[day_str].get("daily_time", 0)
             })
         else:
             # Add days that are part of the roadmap but not yet completed
             records.append({
                 "day": day,
                 "completed": False,
                 "completion_date": "",
                 "daily_time": 0
             })


    return {
        "completed_days": completed_days,
        "total_days": total_days,
        "completion_percentage": completion_percentage,
        "streak": streak,
        "records": sorted(records, key=lambda x: x["day"])
    }


def configure_llm_backend():
    """Configure LLM backend in sidebar"""
    st.sidebar.header("🤖 AI Backend Configuration")

    # Backend selection
    backend_options = [
        "OpenAI (Coming soon)",
        "Anthropic Claude (Coming Soon)",
        "Ollama (Local) (Coming Soon)",
        "Hugging Face",
        "Demo Mode (No API)"
    ]

    selected_backend = st.sidebar.selectbox("Select AI Backend", backend_options)
    st.session_state.llm_backend = selected_backend

    # Backend-specific configuration
    config = {}

    if selected_backend == "OpenAI":
        config['api_key'] = st.sidebar.text_input("OpenAI API Key", type="password")
        config['model'] = st.sidebar.selectbox("Model", ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"])

    elif selected_backend == "Anthropic Claude":
        config['api_key'] = st.sidebar.text_input("Anthropic API Key", type="password")
        config['model'] = st.sidebar.selectbox("Model", ["claude-3-sonnet-20240229", "claude-3-opus-20240229"])

    elif selected_backend == "Ollama (Local)":
        config['base_url'] = st.sidebar.text_input("Ollama Base URL", value="http://localhost:11434")
        config['model'] = st.sidebar.text_input("Model Name", value="llama2")

    elif selected_backend == "Hugging Face":
        config['api_key'] = st.sidebar.text_input("Hugging Face API Key", type="password")
        config['model'] = st.sidebar.text_input("Model Name", value="Qwen/Qwen2.5-7B-Instruct")

    st.session_state.llm_config = config

    # Test connection button to validate connection with llm api
    if st.sidebar.button("Test AI Connection"):
        llm = get_llm_interface()
        response = llm.call_llm("Hello, please respond with 'Connection successful!'", max_tokens=50)
        # This can be improved
        if "Connection successful!" in response:
            st.sidebar.success("✅ Connection successful")
        else:
            st.sidebar.error(f"❌ Connection failed: {response}")


# Main App
def main():
    """Main app logic"""
    init_session_state()

    st.title("TutorAI - Your Intelligent Virtual Tutor")
    st.markdown("*Learn any skill with personalized AI guidance - completely LLM-driven decisions*")

    # Sidebar configuration
    with st.sidebar:
        # Image url for the zenon logo
        st.sidebar.image("https://zenon.ai/docs/layout1/img/logo_Zenon_125x30px.png")

        configure_llm_backend()
        st.header("⚙️ Learning Settings")

        skill_input = st.text_input("What skill do you want to learn?",
                                   value=st.session_state.current_skill,
                                   placeholder="e.g., Machine Learning, Spanish, Guitar, Cooking")

        daily_time = st.slider("Daily study time (minutes)",
                              min_value=10, max_value=180,
                              value=st.session_state.daily_time, step=10)

        if skill_input != st.session_state.current_skill:
            st.session_state.current_skill = skill_input
            st.session_state.chat_messages = []  # Reset chat
            st.session_state.roadmap = {} # Reset roadmap
            st.session_state.user_progress = {} # Reset progress
            st.session_state.study_materials = {} # Reset study materials


        st.session_state.daily_time = daily_time

        # Generate roadmap button
        if st.button("Generate AI Learning Plan") and skill_input:
            if st.session_state.llm_backend == "Demo Mode (No API)":
                st.warning("⚠️ Demo mode active - AI responses will be simulated")
            elif not st.session_state.llm_config.get('api_key') and st.session_state.llm_backend != "Ollama (Local)":
                 st.error(f"Please provide an API key for {st.session_state.llm_backend} in the configuration.")
                 return
            elif st.session_state.llm_backend == "Ollama (Local)" and not st.session_state.llm_config.get('base_url'):
                 st.error("Please provide the Ollama Base URL in the configuration.")
                 return


            with st.spinner("AI is analyzing your skill and creating a personalized learning roadmap..."):
                st.session_state.roadmap = generate_learning_roadmap(skill_input, daily_time)
            st.success("AI-powered learning plan generated!")
            st.rerun()


        # Progress overview
        if st.session_state.current_skill and st.session_state.roadmap:
            progress = get_progress(st.session_state.current_skill)
            if progress['total_days'] > 0:
                st.subheader("Overall Progress")
                st.metric("Completion", f"{progress['completion_percentage']:.1f}%")
                st.metric("Current Streak", f"{progress['streak']} days")


    if not st.session_state.current_skill:
        st.info("👈 Enter a skill you want to learn in the sidebar to get started!")

        st.markdown("""
        ## How TutorAI Works

        **TutorAI is completely AI-driven** - no hardcoded learning paths or preset curricula!

        ### AI-Powered Features:
        - **Smart Skill Analysis**: AI analyzes any skill and estimates learning time, difficulty, and prerequisites
        - **Dynamic Roadmap Generation**: Creates personalized day-by-day learning plans based on your available time
        - **Adaptive Study Materials**: Generates daily lessons, examples, and exercises tailored to your progress
        - **Intelligent Tutoring**: Context-aware AI tutor that adapts to your learning style and questions

        ### LLM-Agnostic Design:
        - Support for OpenAI, Anthropic Claude, local Ollama models, and Hugging Face
        - Easy switching between different AI backends
        - Demo mode available without API keys

        **Just enter any skill you want to learn, and let AI do the rest!**
        """)
        return

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📚 AI Learning Plan", "📖 Study Material", "💬 AI Tutor Chat", "📊 Progress Dashboard"])

    with tab1:
        st.header(f"🎯 AI Learning Plan: {st.session_state.current_skill}")

        if st.session_state.roadmap:
            roadmap = st.session_state.roadmap

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Duration", f"{roadmap['total_days']} days")
            with col2:
                st.metric("Total Hours", f"{roadmap['total_hours']} hours")
            with col3:
                st.metric("Difficulty", roadmap.get('difficulty_level', 'Unknown').title())
            with col4:
                st.metric("Completion Date", roadmap['completion_date'])

            # Prerequisites and key topics section
            if roadmap.get('prerequisites'):
                st.subheader("📋 Prerequisites")
                for prereq in roadmap['prerequisites']:
                    st.write(f"• {prereq}")

            if roadmap.get('key_topics'):
                st.subheader("🎯 Key Learning Topics")
                cols = st.columns(min(3, len(roadmap['key_topics'])))
                for i, topic in enumerate(roadmap['key_topics']):
                    with cols[i % 3]:
                        st.info(f"📌 {topic}")

            st.subheader("📅 Your AI-Generated Learning Roadmap")
            st.markdown(roadmap['roadmap_text'])

            # Regenerate option for learning material
            if st.button("🔄 Regenerate Learning Plan"):
                if st.session_state.llm_backend == "Demo Mode (No API)":
                    st.warning("⚠️ Demo mode active - AI responses will be simulated")
                elif not st.session_state.llm_config.get('api_key') and st.session_state.llm_backend != "Ollama (Local)":
                     st.error(f"Please provide an API key for {st.session_state.llm_backend} in the configuration.")
                     return
                elif st.session_state.llm_backend == "Ollama (Local)" and not st.session_state.llm_config.get('base_url'):
                     st.error("Please provide the Ollama Base URL in the configuration.")
                     return

                with st.spinner("🤖 AI is creating a new learning plan..."):
                    st.session_state.roadmap = generate_learning_roadmap(st.session_state.current_skill, st.session_state.daily_time)
                st.success("AI-powered learning plan generated!")
                st.rerun()

        else:
            st.info("Click 'Generate AI Learning Plan' in the sidebar to let AI create your personalized roadmap!")
            st.markdown("### What the AI will analyze:")
            st.markdown("""
            - **Skill complexity** and learning curve
            - **Time requirements** based on your availability
            - **Prerequisites** and foundational knowledge needed
            - **Learning progression** from basics to advanced
            - **Practical projects** and real-world applications
            """)

    with tab2:
        st.header("📖 AI-Generated Study Material")

        if st.session_state.roadmap:
            progress = get_progress(st.session_state.current_skill)
            current_day = progress['completed_days'] + 1
            total_days = st.session_state.roadmap['total_days']

            if current_day <= total_days:
                st.subheader(f"Day {current_day} of {total_days}")

                # Check if material already exists or not
                cached_material = st.session_state.study_materials.get(
                    st.session_state.current_skill, {}
                ).get(current_day)

                if cached_material:
                    st.markdown(cached_material['content'])
                    st.info(f"📅 Generated on: {cached_material['generated_date'][:10]}")
                else:
                    if st.button("🤖 Generate AI Study Material"):
                         if st.session_state.llm_backend == "Demo Mode (No API)":
                             st.warning("Demo mode active - AI responses will be simulated")
                         elif not st.session_state.llm_config.get('api_key') and st.session_state.llm_backend != "Ollama (Local)":
                              st.error(f"Please provide an API key for {st.session_state.llm_backend} in the configuration.")
                              return
                         elif st.session_state.llm_backend == "Ollama (Local)" and not st.session_state.llm_config.get('base_url'):
                              st.error("Please provide the Ollama Base URL in the configuration.")
                              return

                         with st.spinner("AI is creating personalized study material for today..."):
                             material = generate_study_material(
                                 st.session_state.current_skill,
                                 current_day,
                                 st.session_state.daily_time
                             )
                         st.markdown(material)


                # Mark as complete
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("✅ Mark Day as Complete"):
                        save_progress(st.session_state.current_skill, current_day,
                                    st.session_state.daily_time, st.session_state.roadmap['total_days'])
                        st.success(f"🎉 Day {current_day} completed! Great progress!")
                        st.rerun()

                with col2:
                    if st.button("🔄 Regenerate Material"):
                         if st.session_state.llm_backend == "Demo Mode (No API)":
                             st.warning("⚠️ Demo mode active - AI responses will be simulated")
                         elif not st.session_state.llm_config.get('api_key') and st.session_state.llm_backend != "Ollama (Local)":
                              st.error(f"Please provide an API key for {st.session_state.llm_backend} in the configuration.")
                              return
                         elif st.session_state.llm_backend == "Ollama (Local)" and not st.session_state.llm_config.get('base_url'):
                              st.error("Please provide the Ollama Base URL in the configuration.")
                              return

                         with st.spinner("AI is creating new study material..."):
                             material = generate_study_material(
                                 st.session_state.current_skill,
                                 current_day,
                                 st.session_state.daily_time
                             )
                         st.rerun()

            else:
                st.success("🎓 Congratulations! You've completed your AI-guided learning journey!")
                st.balloons()
        else:
            st.info("Generate an AI learning plan first to access personalized study materials.")

    with tab3:
        st.header("💬 Chat with your AI Tutor")

        if st.session_state.current_skill:
            for message in st.session_state.chat_messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

            st.empty()

            if prompt := st.chat_input(f"Ask anything about {st.session_state.current_skill}"):
              # use input
                st.session_state.chat_messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.write(prompt)


                # Get response from the llm
                with st.chat_message("assistant"):
                    with st.spinner("AI Tutor is thinking..."):
                        # Get context from roadmap and progress
                        progress = get_progress(st.session_state.current_skill)
                        roadmap_context = ""
                        if st.session_state.roadmap:
                            roadmap_context = f"""
                            Learning Context:
                            - Skill being learned: {st.session_state.current_skill}
                            - Currently on Day {progress['completed_days'] + 1} of {st.session_state.roadmap['total_days']}
                            - Difficulty Level: {st.session_state.roadmap.get('difficulty_level', 'intermediate')}
                            - Daily Study Time: {st.session_state.daily_time} minutes
                            - Progress: {progress['completion_percentage']:.1f}% complete
                            - Roadmap: {st.session_state.roadmap.get('roadmap_text', 'No specific roadmap available.')}
                            """

                        system_prompt = f"""You are TutorAI, an expert AI tutor specializing in "{st.session_state.current_skill}".

                        {roadmap_context}

                        Provide helpful, encouraging, and educational responses. Adapt your teaching style to the user's level and progress.
                        Be conversational, supportive, and focus on practical learning.
                        If asked about topics outside your specialization, gently redirect to the learning goal.

                        Use examples, analogies, and break down complex concepts when needed."""

                        llm = get_llm_interface()
                        response = llm.call_llm(prompt, system_prompt, 1000)
                        st.write(response)
                        st.session_state.chat_messages.append({"role": "assistant", "content": response})

        else:
            st.info("Select a skill to start chatting with your AI tutor!")

    with tab4:
        st.header("Learning Progress Dashboard")

        if st.session_state.current_skill and st.session_state.roadmap:
            progress = get_progress(st.session_state.current_skill)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Completion", f"{progress['completion_percentage']:.1f}%",
                         delta=None if progress['completed_days'] == 0 else "+1 day")
            with col2:
                st.metric("Days Completed", f"{progress['completed_days']}/{progress['total_days']}")
            with col3:
                st.metric("Current Streak", f"{progress['streak']} days",
                         delta="🔥" if progress['streak'] > 0 else None)
            with col4:
                days_remaining = progress['total_days'] - progress['completed_days']
                st.metric("Days Remaining", days_remaining)

            # Progress visualization
            if progress['total_days'] > 0 and progress['records']:
                df = pd.DataFrame(progress['records'])

                # Daily progress chart
                st.subheader("Daily Progress")
                fig = px.bar(df, x='day', y='completed',
                           title='Daily Learning Progress',
                           labels={'completed': 'Day Completed', 'day': 'Learning Day'},
                           color='completed',
                           color_discrete_map={True: '#28a745', False: '#dc3545'},
                           height=400) 

                fig.update_layout(showlegend=False)
                fig.update_yaxes(tickvals=[0, 1], ticktext=['Incomplete', 'Completed'])
                st.plotly_chart(fig, use_container_width=True)

                # Weekly progress summary
                if len(df) >= 7:
                    weeks_data = []
                    max_day = max(progress['total_days'], len(df))
                    for week_start in range(1, max_day + 1, 7):
                        week_end = min(week_start + 6, max_day)
                        week_days = list(range(week_start, week_end + 1))
                        completed_this_week = df[df['day'].isin(week_days)]['completed'].sum()
                        total_days_in_week_span = len(week_days) # Days in the week span, could be less than 7 for the last week

                        weeks_data.append({
                            'week': f"Week {(week_start-1)//7 + 1}",
                            'days_completed': completed_this_week,
                            'total_days_in_span': total_days_in_week_span
                        })

                    if weeks_data:
                        st.subheader("📅 Weekly Summary")
                        weeks_df = pd.DataFrame(weeks_data)
                        weeks_df['completion_percentage'] = (weeks_df['days_completed'] / weeks_df['total_days_in_span']) * 100

                        fig_weekly = px.bar(weeks_df, x='week', y='days_completed',
                                          title='Days Completed Per Week',
                                          text='days_completed',
                                          height=400)

                        fig_weekly.update_layout(yaxis_title="Days Completed")
                        st.plotly_chart(fig_weekly, use_container_width=True)

            # Achievements
            st.subheader("🏆 Learning Achievements")
            achievements = []

            if progress['completed_days'] >= 1:
                achievements.append("🎯 First Step - Started your learning journey!")
            if progress['streak'] >= 3:
                achievements.append("🔥 On Fire - 3-day learning streak!")
            if progress['streak'] >= 7:
                achievements.append("⚡ Momentum Master - 7-day streak!")
            if progress['streak'] >= 14:
                achievements.append("💪 Dedication Champion - 2-week streak!")
            if progress['completion_percentage'] >= 25:
                achievements.append("🚀 Quarter Mile - 25% complete!")
            if progress['completion_percentage'] >= 50:
                achievements.append("🏃 Halfway Hero - 50% complete!")
            if progress['completion_percentage'] >= 75:
                achievements.append("🎖️ Almost There - 75% complete!")
            if progress['completion_percentage'] >= 100:
                achievements.append("🎓 Graduate - Learning journey completed!")

            # Display achievements
            if achievements:
                achievement_cols = st.columns(min(3, len(achievements)))
                for i, achievement in enumerate(achievements):
                    with achievement_cols[i % 3]:
                        st.success(achievement)
            else:
                st.info("Start your learning journey to unlock achievements! 🌟")

            # Learning insights powered using llm
            if progress['completed_days'] > 3:
                st.subheader("AI Learning Insights")

                if st.button("🤖 Get AI Progress Analysis"):
                    if st.session_state.llm_backend == "Demo Mode (No API)":
                        st.warning("⚠️ Demo mode active - AI responses will be simulated")
                    elif not st.session_state.llm_config.get('api_key') and st.session_state.llm_backend != "Ollama (Local)":
                         st.error(f"Please provide an API key for {st.session_state.llm_backend} in the configuration.")
                         return
                    elif st.session_state.llm_backend == "Ollama (Local)" and not st.session_state.llm_config.get('base_url'):
                         st.error("Please provide the Ollama Base URL in the configuration.")
                         return

                    with st.spinner("AI is analyzing your learning patterns..."):
                        llm = get_llm_interface()

                        insights_prompt = f"""
                        Analyze this learning progress for the skill "{st.session_state.current_skill}" and provide insights:

                        Days completed: {progress['completed_days']} out of {progress['total_days']}
                        Completion percentage: {progress['completion_percentage']:.1f}%
                        Current streak: {progress['streak']} days
                        Daily study time: {st.session_state.daily_time} minutes
                        Roadmap: {st.session_state.roadmap.get('roadmap_text', 'No roadmap available.')}
                        Recent progress records (last 7 days if available): {progress['records'][-7:]}


                        Provide:
                        1. An assessment of the current progress and pace.
                        2. Analysis of learning patterns (e.g., consistency, speed).
                        3. Motivational feedback tailored to the user's progress.
                        4. Actionable suggestions for improvement or maintaining momentum.
                        5. Identify the next key milestone based on the roadmap and current progress.

                        Be encouraging, constructive, and reference the specific skill and progress metrics.
                        """

                        system_prompt = "You are an AI learning coach providing personalized progress insights and motivation."

                        insights = llm.call_llm(insights_prompt, system_prompt, 1000)
                        st.markdown(insights)

        else:
            st.info("Select a skill and generate a learning plan to see your progress dashboard!")

            # Sample dashboard in case no llm is chosen by the user
            st.markdown("""
            ### 📈 Your Dashboard Will Include:
            - **Real-time progress tracking** with completion percentages
            - **Learning streaks** and consistency metrics
            - **Visual progress charts** showing daily and weekly patterns
            - **Achievement system** with unlockable badges
            - **AI-powered insights** analyzing your learning patterns
            - **Personalized recommendations** for improvement

            Start learning any skill to unlock your personal analytics! 🚀
            """)



    # Footer
    st.markdown("---")
    with st.expander("💡 Tips for Effective Learning with TutorAI"):
        st.markdown("""
        ### Maximize Your Learning:

        **Leverage AI Power:**
        - Ask specific questions to your AI tutor
        - Request examples and practical applications
        - Get the AI to explain concepts in different ways

        **Study Smart:**
        - Stick to your daily time commitment
        - Complete each day's material before moving on
        - Use the chat feature when you're stuck

        **Track Progress:**
        - Mark days as complete to maintain streaks
        - Review your progress dashboard regularly
        - Celebrate achievements along the way

        **Adapt and Iterate:**
        - Regenerate materials if they don't fit your style
        - Adjust daily study time as needed
        - Switch AI backends to find your preferred tutor style

        Powered By **Zenon Analytics**.
        """)



if __name__ == "__main__":
    main()