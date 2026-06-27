import json
import logging
from pathlib import Path

class ArcProcessor:
    def __init__(
        self,
        llm_client,
        prompt_builder,
        state_manager,
        output_dir,
        arc_size=20
    ):
        self.llm = llm_client
        self.prompt_builder = prompt_builder
        self.state_manager = state_manager
        
        self.output_dir = Path(output_dir)
        self.arc_size = arc_size
        
        self.chapter_summary_dir = self.output_dir / "chapter_summaries"
        self.arc_summary_dir = self.output_dir / "arc_summaries"
        self.arc_data_dir = self.output_dir / "arc_data"
        
        self.arc_summary_dir.mkdir(parents=True, exist_ok=True)
        self.arc_data_dir.mkdir(parents=True, exist_ok=True)

    def process_arc(self, arc_number):
        logging.info(f"Retrieving arc data for arc {arc_number} and resetting state")
        
        chapter_summaries = self.load_arc_chapter_summaries(arc_number)
        current_arc = self.state_manager.load_current_arc()
        
        # Calculate the start chapter for the next arc
        next_start_chapter = (arc_number * self.arc_size) + 1
        self.reset_arc(next_start_chapter)
        
        return current_arc, chapter_summaries

    def load_arc_chapter_summaries(self, arc_number):
        start = ((arc_number - 1) * self.arc_size) + 1
        end = arc_number * self.arc_size
        
        summaries = []
        
        for chapter_no in range(start, end + 1):
            path = self.chapter_summary_dir / f"chapter_{chapter_no}.json"
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    summary_data = json.load(f)
                    summary_data["chapter_no"] = chapter_no
                    summaries.append(summary_data)
                    
        return summaries



    def reset_arc(self, next_start_chapter):
        old_arc = self.state_manager.load_current_arc()
        
        new_arc = {
            "arc_name": "",
            "arc_summary": "",
            "start_chapter": next_start_chapter,
            "last_updated_chapter": 0,
            "major_events": [],
            "important_characters": [],
            "important_locations": [],
            "important_items": [],
            "important_organizations": [],
            "arc_themes": []
        }
        
        self.state_manager.save_current_arc(new_arc)
        logging.info(f"Reset current_arc.json for next arc starting at chapter {next_start_chapter}")
