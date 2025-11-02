"""
Email Search Agent - Advanced ART Example
==========================================

Triển khai agent tìm kiếm email sử dụng ART framework,
mô phỏng theo ART•E agent từ OpenPipe.

Tính năng chính:
- Multi-step reasoning cho email search
- Tool usage (search, filter, rank)
- Phức tạp reward function
- Advanced trajectory tracking

Author: Master AI Engineer
Date: November 2025
"""

import asyncio
import json
import random
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import re


class EmailPriority(Enum):
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class Email:
    """Đại diện cho một email trong hệ thống."""
    id: str
    sender: str
    recipient: str
    subject: str
    body: str
    timestamp: datetime
    priority: EmailPriority
    tags: List[str]
    attachments: List[str]
    thread_id: Optional[str] = None


@dataclass
class SearchQuery:
    """Query tìm kiếm email."""
    keywords: List[str]
    sender_filter: Optional[str] = None
    date_range: Optional[Tuple[datetime, datetime]] = None
    priority_filter: Optional[EmailPriority] = None
    has_attachments: Optional[bool] = None


@dataclass
class SearchResult:
    """Kết quả tìm kiếm."""
    emails: List[Email]
    total_count: int
    query_time: float
    confidence_score: float


class EmailDatabase:
    """Mock email database cho training."""
    
    def __init__(self):
        self.emails = self._generate_mock_emails(200)
    
    def _generate_mock_emails(self, count: int) -> List[Email]:
        """Tạo mock emails cho training."""
        emails = []
        senders = [
            "john.doe@company.com", "sarah.smith@client.com", "mike.johnson@vendor.com",
            "anna.wilson@partner.com", "david.brown@support.com", "lisa.davis@marketing.com"
        ]
        
        subjects_templates = [
            "Quarterly Report Q{quarter} {year}",
            "Meeting Request: {topic}",
            "Project Update: {project}",
            "Budget Approval for {department}",
            "Invoice #{number} from {vendor}",
            "Customer Feedback: {product}",
            "Security Alert: {type}",
            "Training Session: {skill}"
        ]
        
        for i in range(count):
            sender = random.choice(senders)
            
            # Generate contextual subject and body
            template = random.choice(subjects_templates)
            if "Quarterly Report" in template:
                subject = template.format(quarter=random.randint(1,4), year=random.randint(2023, 2024))
                body = f"Please find attached the quarterly financial report. Revenue: ${random.randint(100000, 500000)}. Expenses: ${random.randint(50000, 200000)}."
            elif "Meeting Request" in template:
                topics = ["Budget Review", "Project Planning", "Team Building", "Product Launch"]
                subject = template.format(topic=random.choice(topics))
                body = f"I would like to schedule a meeting to discuss {random.choice(topics).lower()}. Available times: Monday 2-4pm, Tuesday 10am-12pm."
            else:
                subject = template.format(
                    project=f"Project-{random.randint(1,20)}",
                    department="Engineering",
                    number=random.randint(1000, 9999),
                    vendor="TechCorp",
                    product="ProductX",
                    type="Phishing Attempt",
                    skill="Python Programming"
                )
                body = f"This is a sample email body for {subject}. Please review and take appropriate action."
            
            email = Email(
                id=f"email_{i:04d}",
                sender=sender,
                recipient="user@company.com",
                subject=subject,
                body=body,
                timestamp=datetime.now() - timedelta(days=random.randint(0, 365)),
                priority=random.choice(list(EmailPriority)),
                tags=random.sample(["work", "urgent", "finance", "project", "meeting", "report"], k=random.randint(1,3)),
                attachments=[f"attachment_{j}.pdf" for j in range(random.randint(0, 2))]
            )
            emails.append(email)
        
        return emails
    
    def search(self, query: SearchQuery) -> SearchResult:
        """Thực hiện tìm kiếm email."""
        start_time = time.time()
        results = []
        
        for email in self.emails:
            match = True
            
            # Keyword matching
            if query.keywords:
                email_text = f"{email.subject} {email.body}".lower()
                keyword_matches = sum(1 for keyword in query.keywords if keyword.lower() in email_text)
                if keyword_matches == 0:
                    match = False
            
            # Sender filter
            if query.sender_filter and query.sender_filter.lower() not in email.sender.lower():
                match = False
            
            # Date range filter
            if query.date_range:
                start_date, end_date = query.date_range
                if not (start_date <= email.timestamp <= end_date):
                    match = False
            
            # Priority filter
            if query.priority_filter and email.priority != query.priority_filter:
                match = False
            
            # Attachment filter
            if query.has_attachments is not None:
                has_attachments = len(email.attachments) > 0
                if has_attachments != query.has_attachments:
                    match = False
            
            if match:
                results.append(email)
        
        query_time = time.time() - start_time
        confidence_score = min(1.0, len(results) / max(1, len(query.keywords)) * 0.8)
        
        return SearchResult(
            emails=results[:10],  # Limit results
            total_count=len(results),
            query_time=query_time,
            confidence_score=confidence_score
        )


class EmailSearchTools:
    """Tools available cho email agent."""
    
    def __init__(self, database: EmailDatabase):
        self.database = database
    
    def search_emails(self, keywords: List[str], **filters) -> SearchResult:
        """Tool: Tìm kiếm emails theo keywords và filters."""
        query = SearchQuery(keywords=keywords, **filters)
        return self.database.search(query)
    
    def get_email_details(self, email_id: str) -> Optional[Email]:
        """Tool: Lấy chi tiết một email cụ thể."""
        for email in self.database.emails:
            if email.id == email_id:
                return email
        return None
    
    def filter_by_priority(self, emails: List[Email], priority: EmailPriority) -> List[Email]:
        """Tool: Filter emails theo priority."""
        return [email for email in emails if email.priority == priority]
    
    def sort_by_relevance(self, emails: List[Email], keywords: List[str]) -> List[Email]:
        """Tool: Sắp xếp emails theo relevance score."""
        def relevance_score(email: Email) -> float:
            text = f"{email.subject} {email.body}".lower()
            score = sum(1 for keyword in keywords if keyword.lower() in text)
            # Boost score for subject matches
            subject_score = sum(2 for keyword in keywords if keyword.lower() in email.subject.lower())
            return score + subject_score
        
        return sorted(emails, key=relevance_score, reverse=True)


class EmailAgentReward:
    """Advanced reward function cho email search agent."""
    
    def __init__(self):
        self.search_scenarios = [
            {
                "description": "Find quarterly reports from last year",
                "expected_keywords": ["quarterly", "report"],
                "expected_filters": {"date_range": True},
                "success_criteria": {"min_results": 2, "keyword_match": True}
            },
            {
                "description": "Find urgent emails from john.doe",
                "expected_keywords": ["urgent"],
                "expected_filters": {"sender_filter": "john.doe", "priority_filter": True},
                "success_criteria": {"min_results": 1, "sender_match": True}
            },
            {
                "description": "Find meeting requests with attachments",
                "expected_keywords": ["meeting"],
                "expected_filters": {"has_attachments": True},
                "success_criteria": {"min_results": 1, "attachment_filter": True}
            }
        ]
    
    def evaluate_search_quality(self, search_result: SearchResult, scenario: Dict) -> float:
        """Đánh giá chất lượng tìm kiếm."""
        score = 0.0
        
        # Base score từ số lượng kết quả
        if search_result.total_count >= scenario["success_criteria"]["min_results"]:
            score += 0.3
        
        # Confidence score
        score += search_result.confidence_score * 0.3
        
        # Query time penalty (faster is better)
        if search_result.query_time < 0.1:
            score += 0.2
        elif search_result.query_time < 0.5:
            score += 0.1
        
        # Relevance của results
        if search_result.emails:
            relevant_count = 0
            for email in search_result.emails[:5]:  # Check top 5
                email_text = f"{email.subject} {email.body}".lower()
                if any(keyword in email_text for keyword in scenario["expected_keywords"]):
                    relevant_count += 1
            
            relevance_ratio = relevant_count / min(5, len(search_result.emails))
            score += relevance_ratio * 0.2
        
        return min(1.0, score)
    
    def evaluate_trajectory(self, trajectory) -> float:
        """Đánh giá overall trajectory performance."""
        # Parse agent actions từ messages
        actions = self._parse_actions_from_trajectory(trajectory)
        
        # Tính component scores
        tool_usage_score = self._evaluate_tool_usage(actions)
        reasoning_score = self._evaluate_reasoning_quality(trajectory)
        efficiency_score = self._evaluate_efficiency(actions)
        
        # Weighted combination
        total_score = (
            tool_usage_score * 0.4 +
            reasoning_score * 0.3 +
            efficiency_score * 0.3
        )
        
        return total_score
    
    def _parse_actions_from_trajectory(self, trajectory) -> List[Dict]:
        """Parse tool usage actions từ trajectory messages."""
        actions = []
        
        for message in trajectory.messages:
            if message.role == "assistant":
                # Simple parsing cho tool calls (mock implementation)
                content = message.content.lower()
                if "search_emails" in content:
                    actions.append({"type": "search", "tool": "search_emails"})
                elif "filter_by_priority" in content:
                    actions.append({"type": "filter", "tool": "filter_by_priority"})
                elif "sort_by_relevance" in content:
                    actions.append({"type": "sort", "tool": "sort_by_relevance"})
        
        return actions
    
    def _evaluate_tool_usage(self, actions: List[Dict]) -> float:
        """Đánh giá hiệu quả sử dụng tools."""
        if not actions:
            return 0.0
        
        # Reward cho việc sử dụng appropriate tools
        search_actions = sum(1 for a in actions if a["type"] == "search")
        filter_actions = sum(1 for a in actions if a["type"] == "filter")
        sort_actions = sum(1 for a in actions if a["type"] == "sort")
        
        # Balanced tool usage gets higher score
        total_actions = len(actions)
        if total_actions == 0:
            return 0.0
        
        # Prefer workflows that search -> filter -> sort
        score = 0.0
        if search_actions > 0:
            score += 0.4
        if filter_actions > 0:
            score += 0.3
        if sort_actions > 0:
            score += 0.3
        
        return min(1.0, score)
    
    def _evaluate_reasoning_quality(self, trajectory) -> float:
        """Đánh giá chất lượng reasoning."""
        reasoning_indicators = [
            "analyzing", "filtering", "searching", "found", "results",
            "keywords", "criteria", "relevant", "priority"
        ]
        
        reasoning_score = 0.0
        for message in trajectory.messages:
            if message.role == "assistant":
                content = message.content.lower()
                indicators_found = sum(1 for indicator in reasoning_indicators if indicator in content)
                reasoning_score += indicators_found / len(reasoning_indicators)
        
        return min(1.0, reasoning_score / max(1, len([m for m in trajectory.messages if m.role == "assistant"])))
    
    def _evaluate_efficiency(self, actions: List[Dict]) -> float:
        """Đánh giá efficiency (fewer actions = better)."""
        if not actions:
            return 0.0
        
        # Optimal range: 2-5 actions
        num_actions = len(actions)
        if 2 <= num_actions <= 5:
            return 1.0
        elif num_actions < 2:
            return 0.5  # Too few actions
        else:
            return max(0.1, 1.0 - (num_actions - 5) * 0.1)  # Penalty for too many actions


class EmailSearchAgent:
    """Advanced email search agent với multi-step reasoning."""
    
    def __init__(self, tools: EmailSearchTools):
        self.tools = tools
        self.conversation_history = []
    
    async def process_request(self, user_request: str) -> str:
        """Xử lý user request và thực hiện email search."""
        
        # Step 1: Analyze request and extract intent
        analysis = self._analyze_request(user_request)
        
        # Step 2: Plan search strategy
        search_plan = self._plan_search_strategy(analysis)
        
        # Step 3: Execute search
        search_results = self._execute_search(search_plan)
        
        # Step 4: Format and return response
        response = self._format_response(search_results, analysis)
        
        return response
    
    def _analyze_request(self, request: str) -> Dict[str, Any]:
        """Phân tích user request để extract intent và parameters."""
        request_lower = request.lower()
        
        analysis = {
            "keywords": [],
            "filters": {},
            "intent": "search",
            "urgency": "normal"
        }
        
        # Extract keywords
        important_words = ["report", "meeting", "urgent", "quarterly", "budget", "invoice", "project"]
        analysis["keywords"] = [word for word in important_words if word in request_lower]
        
        # Extract sender filter
        if "from " in request_lower:
            # Simple extraction (more sophisticated in real implementation)
            sender_match = re.search(r'from (\w+\.?\w+)', request_lower)
            if sender_match:
                analysis["filters"]["sender_filter"] = sender_match.group(1)
        
        # Extract priority filter
        if "urgent" in request_lower:
            analysis["filters"]["priority_filter"] = EmailPriority.URGENT
        elif "high priority" in request_lower:
            analysis["filters"]["priority_filter"] = EmailPriority.HIGH
        
        # Extract attachment requirement
        if "attachment" in request_lower or "attached" in request_lower:
            analysis["filters"]["has_attachments"] = True
        
        # Extract date requirements
        if "last year" in request_lower:
            end_date = datetime.now() - timedelta(days=365)
            start_date = end_date - timedelta(days=365)
            analysis["filters"]["date_range"] = (start_date, end_date)
        elif "this month" in request_lower:
            start_date = datetime.now() - timedelta(days=30)
            analysis["filters"]["date_range"] = (start_date, datetime.now())
        
        return analysis
    
    def _plan_search_strategy(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Lập kế hoạch search strategy."""
        return {
            "primary_search": {
                "keywords": analysis["keywords"],
                "filters": analysis["filters"]
            },
            "refinement_needed": len(analysis["keywords"]) > 0,
            "sorting_required": True
        }
    
    def _execute_search(self, plan: Dict[str, Any]) -> SearchResult:
        """Thực hiện search theo plan."""
        primary_search = plan["primary_search"]
        
        # Perform primary search
        result = self.tools.search_emails(
            keywords=primary_search["keywords"],
            **primary_search["filters"]
        )
        
        # Apply sorting if needed
        if plan["sorting_required"] and result.emails:
            result.emails = self.tools.sort_by_relevance(
                result.emails, 
                primary_search["keywords"]
            )
        
        return result
    
    def _format_response(self, results: SearchResult, analysis: Dict[str, Any]) -> str:
        """Format response cho user."""
        if not results.emails:
            return f"I couldn't find any emails matching your criteria. I searched for {analysis['keywords']} but found 0 results."
        
        response_parts = [
            f"I found {results.total_count} emails matching your search criteria.",
            f"Search completed in {results.query_time:.3f} seconds with {results.confidence_score:.1%} confidence.",
            "\nTop results:"
        ]
        
        for i, email in enumerate(results.emails[:3], 1):
            response_parts.append(
                f"{i}. From: {email.sender}\n"
                f"   Subject: {email.subject}\n"
                f"   Date: {email.timestamp.strftime('%Y-%m-%d')}\n"
                f"   Priority: {email.priority.value}"
            )
        
        if results.total_count > 3:
            response_parts.append(f"\n... and {results.total_count - 3} more results.")
        
        return "\n".join(response_parts)


# Training class và main function sẽ tương tự như basic agent
# nhưng với phức tạp hơn nhiều về reward calculation và trajectory analysis

async def demo_email_agent():
    """Demo email agent capabilities."""
    
    print("🔍 Email Search Agent Demo")
    print("=" * 50)
    
    # Setup
    database = EmailDatabase()
    tools = EmailSearchTools(database)
    agent = EmailSearchAgent(tools)
    reward_function = EmailAgentReward()
    
    # Test scenarios
    scenarios = [
        "Find quarterly reports from last year",
        "Show me urgent emails from john.doe",
        "Find meeting requests with attachments",
        "Get all project updates this month"
    ]
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n📧 Scenario {i}: {scenario}")
        print("-" * 30)
        
        response = await agent.process_request(scenario)
        print(response)
        
        # Mock trajectory cho reward calculation
        mock_trajectory = type('Trajectory', (), {
            'messages': [
                type('Message', (), {'role': 'user', 'content': scenario})(),
                type('Message', (), {'role': 'assistant', 'content': response})()
            ]
        })()
        
        reward = reward_function.evaluate_trajectory(mock_trajectory)
        print(f"\n🎯 Trajectory Reward: {reward:.3f}")


if __name__ == "__main__":
    asyncio.run(demo_email_agent())