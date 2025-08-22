#!/usr/bin/env python3
"""
JEE Expert Enhanced - Temperature 0.7 + Improved Answer Extraction + CoT Support + Few-Shot
Built on proven jee_expert_refined.py foundation with surgical improvements:
- Temperature: 0.3 → 0.7 (enable creative reasoning)  
- Max tokens: 1024 → 1024 (OPTIMIZED: prevent OOM and improve speed)
- Enhanced extraction: Prioritize \\boxed{} format with fallbacks
- CLI temperature control added
- Chain of Thought (CoT) support with sequential execution
- Few-Shot support with adaptive example selection
- Dynamic temperature handling (zero-shot: 0.3, CoT: 0.5, few-shot: 0.2)
- Token overflow protection and adaptive example management
- Backward compatibility with 'both' method preserved
- All existing functionality preserved
- Critical syntax and logic fixes applied
- CLI model selection added
- Professional subject/technique visualizations added
- MEMORY OPTIMIZED: Added surgical cleanup for 120+ questions on Kaggle/Colab
- COMPREHENSIVE INFINITY PROTECTION: Complete protection against infinity/NaN crashes
"""

import json
import torch
import gc
import re
import os
import sys
import math
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import argparse
from typing import Dict, List, Optional, Tuple
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

class EnhancedAnswerExtractor:
    """
    Enhanced answer extractor with improved \\boxed{} prioritization
    Preserves all existing extraction patterns as fallbacks
    COMPREHENSIVE INFINITY PROTECTION: Complete protection against infinity/NaN crashes
    """
    
    def __init__(self, debug=True):
        self.debug = debug
        # Compiled patterns for efficiency (preserved from original)
        self.boxed_pattern = re.compile(r'\\boxed\{([^}]+)\}', re.IGNORECASE)
        self.sentinel_pattern = re.compile(r'>>>\s*(?:<<<)?([^>]+?)(?:>>>)?', re.IGNORECASE)
        
    def extract_answer(self, response: str, question_type: str, problem_data: Dict = None) -> str:
        """
        Enhanced extraction with \\boxed{} priority, preserving all fallbacks
        """
        if not response or not isinstance(response, str):
            return "None"
        
        if self.debug:
            print(f"\n🔍 ENHANCED EXTRACTION from {question_type}:")
            print(f"Response length: {len(response)} chars")
        
        # STEP 1: Try \\boxed{} pattern FIRST (highest priority)
        boxed_result = self._extract_boxed_enhanced(response, question_type)
        if boxed_result != "None":
            if self.debug:
                print(f"✅ BOXED extraction successful: {boxed_result}")
            return boxed_result
        
        # STEP 2: Try sentinel patterns (preserved fallback)
        sentinel_result = self._extract_sentinel(response, question_type)
        if sentinel_result != "None":
            if self.debug:
                print(f"✅ SENTINEL extraction successful: {sentinel_result}")
            return sentinel_result
        
        # STEP 3: Type-specific expert patterns (preserved fallbacks)
        if question_type == "MCQ":
            mcq_result = self._extract_mcq_expert(response)
            if mcq_result != "None":
                return mcq_result
        elif question_type == "MCQ(multiple)":
            mcq_multi_result = self._extract_mcq_multiple_expert(response)
            if mcq_multi_result != "None":
                return mcq_multi_result
        elif question_type in ["Integer", "Numeric"]:
            numeric_result = self._extract_numeric_expert(response)
            if numeric_result != "None":
                return numeric_result
        
        # STEP 4: Natural language fallback (preserved)
        natural_result = self._extract_natural_language(response, question_type)
        if natural_result != "None":
            return natural_result
        
        if self.debug:
            print(f"❌ All extraction methods failed")
        return "None"
    
    def _extract_boxed_enhanced(self, response: str, question_type: str) -> str:
        """Enhanced \\boxed{} extraction with nested brace handling and infinity protection"""
        
        # Enhanced pattern for nested braces
        def extract_balanced_braces(text: str) -> List[str]:
            """Extract content from balanced \\boxed{} expressions"""
            results = []
            pattern = r'\\boxed\{'
            start = 0
            
            while True:
                match = re.search(pattern, text[start:])
                if not match:
                    break
                    
                # Find balanced closing brace
                brace_start = start + match.end() - 1  # Position of opening brace
                brace_count = 1
                pos = brace_start + 1
                
                while pos < len(text) and brace_count > 0:
                    if text[pos] == '{':
                        brace_count += 1
                    elif text[pos] == '}':
                        brace_count -= 1
                    pos += 1
                
                if brace_count == 0:
                    # Extract content between braces
                    content = text[brace_start + 1:pos - 1]
                    results.append(content.strip())
                
                start = pos
            
            return results
        
        # Try balanced brace extraction first
        balanced_matches = extract_balanced_braces(response)
        if balanced_matches:
            # Use the LAST boxed answer (most likely final answer)
            extracted = balanced_matches[-1]
        else:
            # Fallback to simple regex
            matches = self.boxed_pattern.findall(response)
            if not matches:
                return "None"
            extracted = matches[-1].strip()
        
        # Apply basic validation with infinity handling
        validated = self._validate_extracted_answer(extracted, question_type)
        if validated != "None":
            extracted = validated
        
        # Enhanced validation by question type with INFINITY PROTECTION
        if question_type == "Integer":
            # Must be whole number, handle expressions
            try:
                # Handle simple expressions like "12.0" or "3*4"
                if '.' in extracted:
                    float_val = float(extracted)
                    # INFINITY PROTECTION: Handle infinity and NaN values
                    if not math.isfinite(float_val):
                        return "None"
                    if float_val.is_integer():
                        return str(int(float_val))
                else:
                    int_val = int(extracted)
                    return str(int_val)
            except ValueError:
                # Try to extract number from expression
                numbers = re.findall(r'-?\d+', extracted)
                if numbers:
                    return numbers[-1]
            return "None"
        
        elif question_type == "Numeric":
            # Must be valid number
            try:
                float_val = float(extracted)
                # INFINITY PROTECTION: Handle infinity and NaN values
                if not math.isfinite(float_val):
                    return "None"
                return extracted
            except ValueError:
                # Try to extract number from expression
                numbers = re.findall(r'-?\d+\.?\d*', extracted)
                if numbers:
                    return numbers[-1]
            return "None"
        
        elif question_type == "MCQ":
            # Must be single letter A-D, clean from expressions
            letters = re.findall(r'[ABCD]', extracted.upper())
            if letters:
                return letters[0]  # Take first letter found
            return "None"
        
        elif question_type == "MCQ(multiple)":
            # Must be combination of A-D, exact gold format
            letters = re.findall(r'[ABCD]', extracted.upper())
            if letters:
                unique_sorted = ''.join(sorted(set(letters)))
                if len(unique_sorted) > 1:  # Must be multiple
                    return unique_sorted
                elif len(unique_sorted) == 1:
                    return unique_sorted  # Single option is valid
            return "None"
        
        return extracted
    
    def _validate_extracted_answer(self, extracted: str, question_type: str) -> str:
        """Validate extracted answer with infinity/NaN handling"""
        if question_type in ["Integer", "Numeric"]:
            try:
                val = float(extracted)
                # INFINITY PROTECTION: Handle infinity and NaN values
                if not math.isfinite(val) or math.isnan(val):
                    return "None"
                # Reject clearly unreasonable values (likely intermediate calculations)
                if abs(val) > 10000:
                    return "None"
                if question_type == "Integer":
                    if not str(int(val)) == extracted.split('.')[0]:
                        return str(int(val))
                return extracted
            except ValueError:
                return "None"
        return extracted
    
    def _extract_sentinel(self, response: str, question_type: str) -> str:
        """Preserved sentinel extraction logic"""
        matches = self.sentinel_pattern.findall(response)
        if matches:
            candidate = matches[-1].strip()
            return self._clean_answer(candidate, question_type)
        return "None"
    
    def _extract_mcq_expert(self, response: str) -> str:
        """Preserved MCQ extraction logic"""
        response_lower = response.lower()
        
        # Look for clear option indicators
        option_patterns = [
            r'\b(?:answer|option|choice)\s*(?:is\s*)?([abcd])\b',
            r'\b([abcd])\s*(?:is\s*(?:correct|right|answer))',
            r'option\s*([abcd])',
            r'\(([abcd])\)',
        ]
        
        for pattern in option_patterns:
            matches = re.findall(pattern, response_lower)
            if matches:
                return matches[-1].upper()
        
        # Count occurrences of each option
        option_counts = Counter(re.findall(r'\b[abcd]\b', response_lower))
        if option_counts:
            return option_counts.most_common(1)[0][0].upper()
        
        return "None"
    
    def _extract_mcq_multiple_expert(self, response: str) -> str:
        """Enhanced MCQ(multiple) extraction with exact gold format matching"""
        response_lower = response.lower()
        
        # Enhanced patterns for multiple option formats
        multi_patterns = [
            # Standard patterns (preserved)
            r'(?:options?|answers?|choices?)\s*(?:are\s*)?([abcd,\s&and]+)',
            r'([abcd])\s*(?:and|,|\&)\s*([abcd])',
            r'\b([abcd][abcd,\s&and]*[abcd])\b',
            
            # NEW: Enhanced patterns for exact matching
            r'([abcd])\s*,\s*([abcd])\s*(?:,?\s*(?:and\s*)?([abcd]))?',  # "A, B, and C"
            r'([abcd])\s*(?:and|,|\&)\s*([abcd])\s*(?:(?:and|,|\&)\s*([abcd]))?',  # "A and B and C"
            r'\(([abcd])\)\s*(?:and\s*)?\(([abcd])\)\s*(?:(?:and\s*)?\(([abcd])\))?',  # "(A) and (B)"
            r'both\s*([abcd])\s*(?:and|,)\s*([abcd])',  # "both A and B"
            r'all\s*(?:of\s*)?(?:the\s*)?options?\s*([abcd])\s*(?:through|to|-)\s*([abcd])',  # "all options A to C"
        ]
        
        # Try enhanced patterns first
        for pattern in multi_patterns:
            matches = re.findall(pattern, response_lower)
            if matches:
                # Flatten and extract all letters
                all_letters = []
                for match in matches:
                    if isinstance(match, tuple):
                        for letter in match:
                            if letter and letter in 'abcd':
                                all_letters.append(letter.upper())
                    else:
                        # Extract letters from string
                        letters = re.findall(r'[abcd]', match.lower())
                        all_letters.extend([l.upper() for l in letters])
                
                if all_letters:
                    # Return sorted unique letters in exact gold format (no separators)
                    unique_sorted = ''.join(sorted(set(all_letters)))
                    if len(unique_sorted) > 1:  # Must be multiple choice
                        return unique_sorted
        
        # Enhanced fallback: scan for individual options with context
        option_context_patterns = [
            r'([abcd])\s*(?:is|are)?\s*(?:correct|right|true)',
            r'(?:correct|right|true)\s*(?:is|are)?\s*([abcd])',
            r'([abcd])\s*(?:and|,)\s*([abcd])\s*(?:is|are)?\s*(?:correct|right|true)',
        ]
        
        found_options = set()
        for pattern in option_context_patterns:
            matches = re.findall(pattern, response_lower)
            for match in matches:
                if isinstance(match, tuple):
                    for letter in match:
                        if letter and letter in 'abcd':
                            found_options.add(letter.upper())
                else:
                    if match in 'abcd':
                        found_options.add(match.upper())
        
        if len(found_options) > 1:
            return ''.join(sorted(found_options))
        
        # Original fallback logic (preserved)
        options = set(re.findall(r'\b[abcd]\b', response_lower))
        if len(options) > 1:
            return ''.join(sorted(options)).upper()
        elif len(options) == 1:
            return list(options)[0].upper()
        
        return "None"
    
    def _extract_numeric_expert(self, response: str) -> str:
        """Enhanced numeric extraction with better pattern matching and infinity protection"""
        
        # Enhanced patterns with exact matching
        numeric_patterns = [
            r'(?:final\s+)?(?:answer|result|value)\s*(?:is\s*)?(?:approximately\s*)?([+-]?\d+\.?\d*)',
            r'(?:equals?\s*|=\s*)([+-]?\d+\.?\d*)',
            r'([+-]?\d+\.?\d*)\s*(?:is\s*(?:the\s*)?(?:final\s*)?(?:answer|result|value))',
            r'therefore[,\s]+(?:the\s+)?(?:answer\s+is\s+)?([+-]?\d+\.?\d*)',
            r'thus[,\s]+(?:the\s+)?(?:answer\s+is\s+)?([+-]?\d+\.?\d*)',
            r'hence[,\s]+(?:the\s+)?(?:answer\s+is\s+)?([+-]?\d+\.?\d*)',
            
            # NEW: Handle common mathematical expressions
            r'approximately\s*([+-]?\d+\.?\d*)',
            r'roughly\s*([+-]?\d+\.?\d*)',
            r'about\s*([+-]?\d+\.?\d*)',
            r'close\s*to\s*([+-]?\d+\.?\d*)',
        ]
        
        # Try enhanced patterns first
        for pattern in numeric_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                try:
                    # Validate and clean the number
                    num_str = matches[-1].strip()
                    float_val = float(num_str)
                    
                    # INFINITY PROTECTION: Handle infinity and NaN values
                    if not math.isfinite(float_val):
                        continue
                    
                    # For integers, ensure we return integer format
                    if '.' not in num_str or float_val.is_integer():
                        return str(int(float_val))
                    else:
                        return num_str
                except ValueError:
                    continue
        
        # Enhanced fallback: extract all numbers and use context
        all_numbers = re.findall(r'-?\d+\.?\d*', response)
        if all_numbers:
            # Try the last number (most likely final answer)
            try:
                last_num = all_numbers[-1]
                float_val = float(last_num)
                
                # INFINITY PROTECTION: Handle infinity and NaN values
                if not math.isfinite(float_val):
                    pass
                else:
                    # Return in appropriate format
                    if '.' not in last_num or float_val.is_integer():
                        return str(int(float_val))
                    else:
                        return last_num
            except ValueError:
                pass
        
        return "None"
    
    def _extract_natural_language(self, response: str, question_type: str) -> str:
        """Preserved natural language extraction as final fallback"""
        # Look for conclusive statements
        conclusion_patterns = [
            r'therefore[,\s]+(?:the\s+)?(?:answer\s+is\s+)?(.+?)(?:\.|$)',
            r'thus[,\s]+(?:the\s+)?(?:answer\s+is\s+)?(.+?)(?:\.|$)',
            r'(?:the\s+)?(?:final\s+)?answer\s+is\s+(.+?)(?:\.|$)',
            r'(?:the\s+)?result\s+is\s+(.+?)(?:\.|$)',
        ]
        
        for pattern in conclusion_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                candidate = matches[-1].strip()
                cleaned = self._clean_answer(candidate, question_type)
                if cleaned != "None":
                    return cleaned
        
        return "None"
    
    def _clean_answer(self, candidate: str, question_type: str) -> str:
        """Preserved answer cleaning logic with infinity protection"""
        if not candidate:
            return "None"
        
        candidate = candidate.strip()
        
        if question_type == "MCQ":
            # Extract single letter
            letters = re.findall(r'[ABCD]', candidate.upper())
            return letters[0] if letters else "None"
        
        elif question_type == "MCQ(multiple)":
            # Extract and sort multiple letters
            letters = re.findall(r'[ABCD]', candidate.upper())
            return ''.join(sorted(set(letters))) if letters else "None"
        
        elif question_type in ["Integer", "Numeric"]:
            # Extract number with infinity protection
            numbers = re.findall(r'-?\d+\.?\d*', candidate)
            if numbers:
                try:
                    float_val = float(numbers[0])
                    # INFINITY PROTECTION: Handle infinity and NaN values
                    if not math.isfinite(float_val):
                        pass
                    else:
                        if question_type == "Integer":
                            return str(int(float_val))
                        else:
                            return str(float_val)
                except ValueError:
                    pass
        
        return "None"


class JEEExpertEnhanced:
    """
    Enhanced JEE Expert with improved temperature and extraction + CoT support + Few-Shot
    Built on proven foundation with surgical improvements
    """
    
    def __init__(self, temperature=0.3, method='zero_shot', temp_cot=0.2, temp_few_shot=0.2, max_examples=1, few_shot_examples_path='few_shot_examples.json', model_name="mistralai/Mistral-7B-Instruct-v0.3"):
        # Parameter validation
        valid_methods = ['zero_shot', 'cot', 'few_shot', 'both', 'all']
        if method not in valid_methods:
            raise ValueError(f"Invalid method '{method}'. Must be one of: {valid_methods}")
        
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got {temperature}")
        
        if not (0.0 <= temp_cot <= 2.0):
            raise ValueError(f"CoT temperature must be between 0.0 and 2.0, got {temp_cot}")
        
        if not (0.0 <= temp_few_shot <= 2.0):
            raise ValueError(f"Few-shot temperature must be between 0.0 and 2.0, got {temp_few_shot}")
        
        if not (1 <= max_examples <= 5):
            raise ValueError(f"Max examples must be between 1 and 5, got {max_examples}")
        
        self.device = None
        self.model = None
        self.tokenizer = None
        self.extractor = EnhancedAnswerExtractor(debug=True)
        self.temperature = temperature
        self.method = method
        self.temp_cot = temp_cot
        self.temp_few_shot = temp_few_shot
        self.max_examples = max_examples
        self.few_shot_examples_path = few_shot_examples_path
        self.model_name = model_name  # Store model name for later use
        self.current_method = method  # Track current method for dynamic temperature
        self.few_shot_examples = {}  # Store loaded examples
        self.few_shot_available = False  # Track if few-shot examples are available
        
        # Load few-shot examples if needed
        if method in ['few_shot', 'both', 'all']:
            self.few_shot_available = self._load_few_shot_examples(few_shot_examples_path)
            if not self.few_shot_available and method == 'few_shot':
                print("⚠️ Few-shot examples not available, method will fallback to zero-shot during execution")
        
    def _load_few_shot_examples(self, examples_path: str) -> bool:
        """Load few-shot examples from specified path with robust error handling"""
        try:
            # Check if file exists
            if not os.path.exists(examples_path):
                print(f"❌ Few-shot examples file not found: {examples_path}")
                print("💡 Please ensure few_shot_examples.json is available or specify correct path with --few_shot_examples")
                return False
            
            # Check if file is readable
            if not os.access(examples_path, os.R_OK):
                print(f"❌ Few-shot examples file not readable: {examples_path}")
                return False
            
            # Load the file
            with open(examples_path, 'r', encoding='utf-8') as f:
                self.few_shot_examples = json.load(f)
            
            # Validate structure
            if not isinstance(self.few_shot_examples, dict):
                print(f"❌ Invalid few-shot examples format: expected dict, got {type(self.few_shot_examples)}")
                return False
            
            expected_subjects = ['phy', 'chem', 'math']
            expected_types = ['MCQ', 'MCQ(multiple)', 'Integer', 'Numeric']
            
            valid_examples = 0
            missing_examples = []
            
            for subject in expected_subjects:
                if subject in self.few_shot_examples:
                    for qtype in expected_types:
                        if qtype in self.few_shot_examples[subject]:
                            # Validate example structure
                            example = self.few_shot_examples[subject][qtype]
                            if isinstance(example, dict) and 'problem' in example and 'solution' in example:
                                valid_examples += 1
                            else:
                                missing_examples.append(f"{subject}.{qtype} (invalid structure)")
                        else:
                            missing_examples.append(f"{subject}.{qtype}")
                else:
                    for qtype in expected_types:
                        missing_examples.append(f"{subject}.{qtype}")
            
            print(f"✅ Few-shot examples loaded from: {examples_path}")
            print(f"✅ Validated {valid_examples}/12 example combinations")
            
            if missing_examples and len(missing_examples) <= 6:  # Only warn if not too many missing
                print(f"⚠️ Missing examples: {', '.join(missing_examples[:3])}{'...' if len(missing_examples) > 3 else ''}")
            
            # Consider it successful if we have at least 6 examples (50% coverage)
            if valid_examples >= 6:
                return True
            else:
                print(f"❌ Insufficient examples: {valid_examples}/12. Need at least 6 for reliable few-shot performance.")
                return False
                
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in few-shot examples file: {e}")
            return False
        except UnicodeDecodeError as e:
            print(f"❌ File encoding error in few-shot examples: {e}")
            return False
        except Exception as e:
            print(f"❌ Failed to load few-shot examples: {e}")
            return False
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text using tokenizer with robust fallback"""
        if not text:
            return 0
            
        if self.tokenizer:
            try:
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                return len(tokens)
            except Exception:
                pass  # Fall through to estimation
        
        # Robust estimation: ~3.5 characters per token for English text
        return max(1, len(text) // 4)
    
    def _select_examples(self, question_type: str, subject: str) -> List[Dict]:
        """Smart example selection with fallback logic and validation"""
        selected_examples = []
        
        if not self.few_shot_available or not self.few_shot_examples:
            return selected_examples
        
        # Primary: Match both subject and question_type
        if subject in self.few_shot_examples and question_type in self.few_shot_examples[subject]:
            example = self.few_shot_examples[subject][question_type]
            if isinstance(example, dict) and 'problem' in example and 'solution' in example:
                selected_examples.append({
                    'subject': subject,
                    'type': question_type,
                    'problem': example['problem'],
                    'solution': example['solution']
                })
        
        # If no subject match or need more examples, try other subjects with same type
        if len(selected_examples) < self.max_examples:
            for subj in ['phy', 'chem', 'math']:
                if subj != subject and subj in self.few_shot_examples:
                    if question_type in self.few_shot_examples[subj]:
                        example = self.few_shot_examples[subj][question_type]
                        if isinstance(example, dict) and 'problem' in example and 'solution' in example:
                            selected_examples.append({
                                'subject': subj,
                                'type': question_type,
                                'problem': example['problem'],
                                'solution': example['solution']
                            })
                            if len(selected_examples) >= self.max_examples:
                                break
        
        return selected_examples[:self.max_examples]
    
    def _format_few_shot_examples(self, examples: List[Dict], question_type: str) -> str:
        """Format examples for prompt inclusion with token efficiency"""
        if not examples:
            return ""
        
        formatted_parts = []
        
        for i, example in enumerate(examples):
            example_text = f"""
EXAMPLE {i+1}:
PROBLEM: {example['problem']}

SOLUTION: {example['solution']}
"""
            formatted_parts.append(example_text.strip())
        
        examples_text = "\n\n".join(formatted_parts)
        
        # Add instruction for new problem
        examples_text += f"\n\nNow solve this new {question_type} problem following the same format:"
        
        return examples_text
    
    def _monitor_memory(self, checkpoint_name: str = ""):
        """OPTIMIZED: Monitor memory usage for debugging large datasets"""
        try:
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                print(f"🔍 {checkpoint_name} - GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
                
                # Warning if memory usage is high
                if allocated > 14.0:  # Close to 16GB limit
                    print(f"⚠️ High GPU memory usage detected: {allocated:.2f}GB")
        except Exception as e:
            print(f"⚠️ Memory monitoring error: {e}")
    
    def _get_method_color(self, method_name: str) -> str:
        """Get consistent DISTINCT colors for each method type"""
        method_colors = {
            'zero_shot': '#FF4444',     # Bright Red - Zero-shot
            'zero-shot': '#FF4444',     # Bright Red - Zero-shot (alternative format)
            'few_shot': '#FFD700',      # Bright Yellow - Few-shot  
            'few-shot': '#FFD700',      # Bright Yellow - Few-shot (alternative format)
            'cot': '#0066CC',           # Deep Blue - Chain-of-Thought
            'chain-of-thought': '#0066CC', # Deep Blue - Chain-of-Thought (alternative format)
            'self_consistency': '#00AA00', # Green - Self-consistency
            'ensemble': '#FF6600'       # Orange - Ensemble methods
        }
        # Normalize method name
        normalized = method_name.lower().replace('_', '-')
        return method_colors.get(normalized, '#888888')  # Default gray for unknown methods
    
    def detect_platform(self):
        """Preserved platform detection logic"""
        if 'KAGGLE_WORKING_DIR' in os.environ:
            return 'kaggle'
        elif 'COLAB_GPU' in os.environ:
            return 'colab'
        else:
            return 'local'
    
    def setup_device(self):
        """Preserved device setup logic"""
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"✅ CUDA available: {torch.cuda.get_device_name()}")
            print(f"📊 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            self.device = torch.device('cpu')
            print("⚠️ Using CPU (CUDA not available)")
        
        return self.device
    
    def load_model(self):
        """OPTIMIZED: Enhanced model loading with memory optimization"""
        platform = self.detect_platform()
        print(f"🚀 Platform detected: {platform}")
        
        self.setup_device()
        
        print(f"📥 Loading model: {self.model_name}")
        
        # Preserved quantization configuration
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        try:
            # Load tokenizer (preserved)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                padding_side='left'
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # OPTIMIZED: Enhanced model loading with memory optimization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True  # SURGICAL FIX: Memory optimization
            )
            
            print("✅ Model loaded successfully with 4-bit quantization and memory optimization")
            
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            raise
    
    def load_dataset(self, dataset_path: str, max_problems: int = 20) -> List[Dict]:
        """OPTIMIZED: Updated dataset loading with actual dataset.json field validation"""
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset not found: {dataset_path}")
            return []
        
        try:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not isinstance(data, list):
                print(f"❌ Expected list format, got {type(data)}")
                return []
            
            problems = data[:max_problems]
            print(f"✅ Loaded {len(problems)} problems from {dataset_path}")
            
            # SURGICAL FIX: Validate actual dataset.json field structure
            if problems:
                sample = problems[0]
                required_fields = ['index', 'gold', 'type']  # UPDATED: Actual fields in dataset.json
                missing = [f for f in required_fields if f not in sample]
                if missing:
                    print(f"⚠️ Missing fields in dataset: {missing}")
                else:
                    print(f"✅ Dataset structure validated - using actual dataset.json fields")
            
            return problems
            
        except Exception as e:
            print(f"❌ Dataset loading error: {e}")
            return []
    
    def get_enhanced_prompt(self, problem: Dict) -> str:
        """Enhanced prompts with \\boxed{} requirement + CoT + Few-Shot support - uses actual dataset.json fields"""
        # Access fields directly from dataset.json structure
        question_type = problem.get('type', 'MCQ')
        question_text = problem.get('question', '')
        subject = problem.get('subject', 'general')
        
        # Base subject-specific instructions (preserved)
        subject_focus = {
            'phy': "PHYSICS FOCUS: Use fundamental physics principles, check units, verify magnitude.",
            'chem': "CHEMISTRY FOCUS: Apply chemical principles, consider molecular structures, use standard values.",
            'math': "MATHEMATICS FOCUS: Apply rigorous mathematical techniques, verify calculations, check domain/range."
        }.get(subject, "Apply fundamental principles correctly.")
        
        # Enhanced CoT instruction generator
        def get_cot_instructions(question_type: str, subject: str) -> str:
            """Generate subject-specific structured CoT instructions"""
            if self.current_method != 'cot':
                return ""
            
            base_cot = {
                'phy': {
                    'MCQ': "\n- Step 1: Identify given parameters and physical laws\n- Step 2: Analyze each option using fundamental principles\n- Step 3: Check units and physical reasonableness\n- Step 4: Select the option that satisfies all conditions",
                    'MCQ(multiple)': "\n- Step 1: Identify the physical concept and given data\n- Step 2: Evaluate each option independently using physics principles\n- Step 3: Verify units and magnitudes for each option\n- Step 4: Select ALL options that are physically correct",
                    'Integer': "\n- Step 1: Identify relevant physics equations and given values\n- Step 2: Set up the problem with proper variable definitions\n- Step 3: Solve step-by-step with unit analysis\n- Step 4: Round to nearest integer and verify physical sense",
                    'Numeric': "\n- Step 1: Write down known values and required physics equations\n- Step 2: Substitute values with proper unit conversion\n- Step 3: Calculate with appropriate significant figures\n- Step 4: Verify the result's physical reasonableness"
                },
                'chem': {
                    'MCQ': "\n- Step 1: Identify chemical concepts and given information\n- Step 2: Apply chemical principles to analyze each option\n- Step 3: Check molecular structures and stoichiometry\n- Step 4: Choose the chemically correct option",
                    'MCQ(multiple)': "\n- Step 1: Understand the chemical system and conditions\n- Step 2: Evaluate each option using chemical principles\n- Step 3: Consider reaction mechanisms and equilibria\n- Step 4: Select ALL chemically valid options",
                    'Integer': "\n- Step 1: Identify the chemical concept and given data\n- Step 2: Write relevant chemical equations or formulas\n- Step 3: Perform calculations with proper stoichiometry\n- Step 4: Round to nearest integer and verify chemical sense",
                    'Numeric': "\n- Step 1: Write chemical equations and identify given values\n- Step 2: Apply stoichiometry or equilibrium principles\n- Step 3: Calculate with appropriate precision\n- Step 4: Check if the answer makes chemical sense"
                },
                'math': {
                    'MCQ': "\n- Step 1: Identify the mathematical concept and given conditions\n- Step 2: Apply relevant theorems or formulas to each option\n- Step 3: Verify calculations and check edge cases\n- Step 4: Select the mathematically correct option",
                    'MCQ(multiple)': "\n- Step 1: Understand the mathematical problem and constraints\n- Step 2: Test each option using appropriate mathematical methods\n- Step 3: Verify solutions satisfy all given conditions\n- Step 4: Select ALL mathematically valid options",
                    'Integer': "\n- Step 1: Identify the mathematical technique required\n- Step 2: Set up equations or apply relevant formulas\n- Step 3: Solve systematically with algebraic manipulation\n- Step 4: Verify the integer result satisfies all conditions",
                    'Numeric': "\n- Step 1: Determine the appropriate mathematical approach\n- Step 2: Apply calculus, algebra, or other techniques\n- Step 3: Calculate with proper mathematical precision\n- Step 4: Verify the solution is within the valid domain"
                }
            }
            
            # Get subject-specific instructions, fallback to generic if needed
            subject_instructions = base_cot.get(subject, base_cot['math'])
            return subject_instructions.get(question_type, "\n- Think step by step and show your reasoning clearly")
        
        # Type-specific prompts with ADDED \\boxed{} requirement
        if question_type == "MCQ":
            system = """You are a JEE Advanced expert with deep knowledge in Physics, Chemistry, and Mathematics.

INSTRUCTIONS:
- Apply fundamental principles correctly
- Use standard formulas and constants
- Double-check your approach before concluding
- Choose exactly ONE option: A, B, C, or D"""

            # ADD ENHANCED COT INSTRUCTIONS
            system += get_cot_instructions(question_type, subject)
            
            system += """

FORMAT: >>> \\boxed{A}
CRITICAL: End your response with >>> \\boxed{ANSWER} where ANSWER is your chosen option."""
            
        elif question_type == "MCQ(multiple)":
            system = """You are a JEE Advanced expert with deep knowledge in Physics, Chemistry, and Mathematics.

INSTRUCTIONS:
- Apply fundamental principles correctly
- Evaluate EACH option independently
- Multiple options may be correct
- Use standard formulas and constants"""

            # ADD ENHANCED COT INSTRUCTIONS
            system += get_cot_instructions(question_type, subject)
            
            system += """

FORMAT: >>> \\boxed{ACD}
CRITICAL: End your response with >>> \\boxed{ANSWER} where ANSWER contains all correct options."""
            
        elif question_type == "Integer":
            system = """You are a JEE Advanced expert specializing in precise calculations.

INSTRUCTIONS:
- Apply correct formulas and principles
- Perform calculations carefully
- Verify your answer makes physical/chemical sense
- Round to nearest integer if needed
- Answer must be a whole number"""

            # ADD ENHANCED COT INSTRUCTIONS
            system += get_cot_instructions(question_type, subject)
            
            system += """

FORMAT: >>> \\boxed{42}
CRITICAL: End your response with >>> \\boxed{ANSWER} where ANSWER is your final integer only."""
            
        elif question_type == "Numeric":
            system = """You are a JEE Advanced expert specializing in precise numerical solutions.

INSTRUCTIONS:
- Apply correct formulas and principles
- Perform calculations with high precision
- Check units and dimensional analysis
- Verify magnitude is reasonable
- Give answer to appropriate significant figures"""

            # ADD ENHANCED COT INSTRUCTIONS
            system += get_cot_instructions(question_type, subject)
            
            system += """

FORMAT: >>> \\boxed{3.14}
CRITICAL: End your response with >>> \\boxed{ANSWER} where ANSWER is your final numerical result only."""
        
        else:
            system = f"""You are a JEE Advanced expert. Solve this {question_type} problem step by step."""
            
            # ADD ENHANCED COT INSTRUCTIONS
            system += get_cot_instructions(question_type, subject)
            
            system += f"""
CRITICAL: End your response with >>> \\boxed{ANSWER} where ANSWER is your final result."""
        
        # Add subject focus
        system += f"\n{subject_focus}"
        
        # Handle few-shot examples with token management
        examples_text = ""
        if self.current_method == 'few_shot' and self.few_shot_available:
            # Select appropriate examples
            examples = self._select_examples(question_type, subject)
            if examples:
                examples_text = self._format_few_shot_examples(examples, question_type)
                
                # Token overflow protection
                system_tokens = self._count_tokens(system)
                examples_tokens = self._count_tokens(examples_text)
                question_tokens = self._count_tokens(question_text)
                
                total_input_tokens = system_tokens + examples_tokens + question_tokens + 100  # buffer
                
                if total_input_tokens > 900:  # OPTIMIZED: Leave room for 1024 token response
                    print(f"⚠️ Token overflow risk: {total_input_tokens} tokens. Reducing examples.")
                    # Try with shorter examples or no examples
                    if len(examples) > 1:
                        examples = examples[:1]
                        examples_text = self._format_few_shot_examples(examples, question_type)
                        examples_tokens = self._count_tokens(examples_text)
                        total_input_tokens = system_tokens + examples_tokens + question_tokens + 100
                    
                    if total_input_tokens > 900:
                        # Use minimal example format
                        if examples:
                            example = examples[0]
                            examples_text = f"EXAMPLE: {example['solution']}\n\nNow solve:"
                            examples_tokens = self._count_tokens(examples_text)
                            total_input_tokens = system_tokens + examples_tokens + question_tokens + 100
                        
                        if total_input_tokens > 900:
                            # No examples, fallback to zero-shot
                            examples_text = ""
                            print("⚠️ Falling back to zero-shot due to token constraints")
        
        # Construct full prompt (preserved structure with examples)
        if examples_text:
            prompt = f"<s>[INST] {system}\n\n{examples_text}\n\nPROBLEM:\n{question_text} [/INST]"
        else:
            prompt = f"<s>[INST] {system}\n\nPROBLEM:\n{question_text} [/INST]"
        
        return prompt
    
    def generate_response(self, prompt: str) -> str:
        """OPTIMIZED: Enhanced generation with reduced tokens and dynamic temperature"""
        if not self.model or not self.tokenizer:
            print("❌ Model not loaded")
            return ""
        
        # Dynamic temperature selection
        if self.current_method == 'cot':
            current_temp = self.temp_cot
        elif self.current_method == 'few_shot':
            current_temp = self.temp_few_shot
        else:
            current_temp = self.temperature
        
        try:
            # Preserved tokenization logic
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # SURGICAL FIX: Optimized generation parameters with reduced tokens
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,        # OPTIMIZED: Reduced from 2048 to 1024
                    temperature=current_temp,   # DYNAMIC TEMPERATURE
                    top_p=0.95,
                    do_sample=True,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Preserved response extraction
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if len(full_response) <= len(prompt):
                return ""
            
            response = full_response[len(prompt):].strip()
            return response
            
        except Exception as e:
            print(f"❌ Generation failed: {e}")
            return ""
    
    def evaluate_answer(self, predicted: str, gold: str, question_type: str) -> bool:
        """Preserved evaluation logic with infinity protection"""
        if predicted == "None" or not predicted:
            return False
        
        if question_type == "MCQ":
            return predicted.upper() == gold.upper()
        
        elif question_type == "MCQ(multiple)":
            pred_set = set(predicted.upper())
            gold_set = set(gold.upper())
            return pred_set == gold_set
        
        elif question_type == "Integer":
            try:
                pred_val = float(predicted)
                gold_val = float(gold)
                # INFINITY PROTECTION: Handle infinity and NaN values
                if not math.isfinite(pred_val) or not math.isfinite(gold_val):
                    return False
                return int(pred_val) == int(gold_val)
            except:
                return False
        
        elif question_type == "Numeric":
            try:
                pred_val = float(predicted)
                gold_val = float(gold)
                # INFINITY PROTECTION: Handle infinity and NaN values
                if not math.isfinite(pred_val) or not math.isfinite(gold_val):
                    return False
                return abs(pred_val - gold_val) < 0.01
            except:
                return False
        
        return False
    
    def _run_single_evaluation(self, problems: List[Dict], method: str, method_label: str = "") -> Dict:
        """OPTIMIZED: Run evaluation with enhanced memory management"""
        # Validate method parameter
        valid_methods = ['zero_shot', 'cot', 'few_shot']
        if method not in valid_methods:
            print(f"⚠️ Invalid method '{method}', falling back to 'zero_shot'")
            method = 'zero_shot'
        
        # Improved method fallback logic
        original_method = method
        if method == 'few_shot' and not self.few_shot_available:
            print("⚠️ Few-shot examples not available, falling back to zero-shot")
            method = 'zero_shot'
            method_label = method_label.replace('FEW-SHOT', 'ZERO-SHOT (Few-shot unavailable)')
        
        self.current_method = method
        
        # Initialize tracking
        correct = 0
        total = 0
        results_by_type = {
            'MCQ': {'correct': 0, 'total': 0},
            'MCQ(multiple)': {'correct': 0, 'total': 0},
            'Integer': {'correct': 0, 'total': 0},
            'Numeric': {'correct': 0, 'total': 0}
        }
        
        detailed_results = []
        
        # Dynamic temperature selection
        if method == 'cot':
            current_temp = self.temp_cot
        elif method == 'few_shot':
            current_temp = self.temp_few_shot
        else:
            current_temp = self.temperature
        
        print(f"\n🎯 {method_label} (temp={current_temp})...")
        if original_method != method:
            print(f"   Note: Requested {original_method} but using {method} due to availability")
        
        for i, problem in enumerate(problems):
            print(f"\n{'='*25} PROBLEM {i+1}/{len(problems)} {'='*25}")
            
            # Access fields directly from dataset.json structure
            question_type = problem.get('type', 'MCQ')
            gold_answer = problem.get('gold', '')
            question_id = str(problem.get('index', f'Q{i+1}'))
            subject = problem.get('subject', 'unknown')
            
            print(f"🎯 ID: {question_id}")
            print(f"🎯 Type: {question_type}")
            print(f"🎯 Subject: {subject}")
            print(f"🎯 Gold: {gold_answer}")
            
            # Generate response with method-specific parameters
            prompt = self.get_enhanced_prompt(problem)
            raw_response = self.generate_response(prompt)
            
            if not raw_response:
                print("❌ Empty response")
                continue
            
            # Extract answer with enhanced extraction
            predicted_answer = self.extractor.extract_answer(raw_response, question_type, problem)
            
            # Evaluate
            is_correct = self.evaluate_answer(predicted_answer, gold_answer, question_type)
            
            print(f"🤖 Predicted: {predicted_answer}")
            print(f"{'✅' if is_correct else '❌'} {'CORRECT' if is_correct else 'INCORRECT'}")
            
            # Update counters
            total += 1
            if is_correct:
                correct += 1
                results_by_type[question_type]['correct'] += 1
            results_by_type[question_type]['total'] += 1
            
            # Store detailed result with consistent field names (use original method for tracking)
            detailed_results.append({
                'question_id': question_id,
                'question_type': question_type,
                'subject': subject,
                'gold_answer': gold_answer,
                'predicted_answer': predicted_answer,
                'is_correct': is_correct,
                'method': original_method,  # Track what was requested
                'actual_method': method,    # Track what was actually used
                'temperature': current_temp,
                'raw_response': raw_response[:500] + "..." if len(raw_response) > 500 else raw_response
            })
            
            # SURGICAL FIX: Memory cleanup after each inference
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as cuda_error:
                print(f"⚠️ CUDA cleanup warning after inference: {cuda_error}")
        
        # Return results dictionary
        return {
            'method': original_method,  # What was requested
            'actual_method': method,    # What was actually used
            'temperature': current_temp,
            'correct': correct,
            'total': total,
            'accuracy': (correct / total * 100) if total > 0 else 0,
            'results_by_type': results_by_type,
            'detailed_results': detailed_results
        }
    
    def _print_comparison(self, results1: Dict, results2: Dict):
        """Print comparison between two methods"""
        print("\n" + "="*70)
        print("📊 SEQUENTIAL METHOD COMPARISON RESULTS")
        print("="*70)
        
        method1_name = results1.get('actual_method', results1['method']).upper()
        method2_name = results2.get('actual_method', results2['method']).upper()
        
        print(f"🎯 {method1_name} (temp={results1['temperature']}):")
        print(f"   Accuracy: {results1['correct']}/{results1['total']} = {results1['accuracy']:.1f}%")
        
        print(f"🎯 {method2_name} (temp={results2['temperature']}):")
        print(f"   Accuracy: {results2['correct']}/{results2['total']} = {results2['accuracy']:.1f}%")
        
        improvement = results2['accuracy'] - results1['accuracy']
        print(f"\n📈 IMPROVEMENT: {improvement:+.1f}%")
        
        print(f"\n📋 BY QUESTION TYPE:")
        all_types = set(results1['results_by_type'].keys()) | set(results2['results_by_type'].keys())
        for qtype in sorted(all_types):
            stats1 = results1['results_by_type'].get(qtype, {'correct': 0, 'total': 0})
            stats2 = results2['results_by_type'].get(qtype, {'correct': 0, 'total': 0})
            
            if stats1['total'] > 0 or stats2['total'] > 0:
                acc1 = (stats1['correct'] / stats1['total'] * 100) if stats1['total'] > 0 else 0
                acc2 = (stats2['correct'] / stats2['total'] * 100) if stats2['total'] > 0 else 0
                type_improvement = acc2 - acc1
                print(f"   {qtype:12}: {acc1:5.1f}% → {acc2:5.1f}% ({type_improvement:+.1f}%)")
    
    def _print_three_way_comparison(self, results_zero: Dict, results_few: Dict, results_cot: Dict):
        """Print three-way comparison for all methods"""
        print("\n" + "="*80)
        print("📊 THREE-WAY METHOD COMPARISON RESULTS")
        print("="*80)
        
        methods_data = [
            ("ZERO-SHOT", results_zero),
            ("FEW-SHOT", results_few), 
            ("CHAIN-OF-THOUGHT", results_cot)
        ]
        
        for method_name, results in methods_data:
            actual_method = results.get('actual_method', results['method']).upper()
            display_name = method_name if actual_method == results['method'].upper() else f"{method_name} ({actual_method})"
            print(f"🎯 {display_name} (temp={results['temperature']}):")
            print(f"   Accuracy: {results['correct']}/{results['total']} = {results['accuracy']:.1f}%")
        
        # Find best method
        best_accuracy = max(r[1]['accuracy'] for r in methods_data)
        best_method = next(r[0] for r in methods_data if r[1]['accuracy'] == best_accuracy)
        
        print(f"\n🏆 BEST METHOD: {best_method} ({best_accuracy:.1f}%)")
        
        print(f"\n📋 BY QUESTION TYPE:")
        all_types = set()
        for _, results in methods_data:
            all_types.update(results['results_by_type'].keys())
        
        for qtype in sorted(all_types):
            print(f"   {qtype:12}:", end="")
            for method_name, results in methods_data:
                stats = results['results_by_type'].get(qtype, {'correct': 0, 'total': 0})
                acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                print(f" {method_name[:4]}:{acc:5.1f}%", end="")
            print()
    
    def _create_master_performance_heatmap(self, all_results: List[Dict]):
        """OPTIMIZED: Create single consolidated performance heatmap with model name"""
        if not all_results:
            print("⚠️ No results provided for heatmap")
            return
            
        try:
            # Extract model name for filename and title
            model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
            model_display = self.model_name.split('/')[-1]
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Prepare comprehensive data matrix
            subjects = ['phy', 'chem', 'math']
            question_types = ['MCQ', 'MCQ(multiple)', 'Integer', 'Numeric']
            methods = []
            
            # Build method list
            for result_set in all_results:
                method_name = result_set['actual_method'].replace('_', '-').title()
                methods.append(f"{method_name}")
            
            # Create accuracy matrix: [methods x (subjects * question_types)]
            combined_categories = []
            for subject in subjects:
                for qtype in question_types:
                    combined_categories.append(f"{subject.title()}\n{qtype}")
            
            accuracy_matrix = []
            for result_set in all_results:
                row = []
                for subject in subjects:
                    for qtype in question_types:
                        # Calculate accuracy for this subject and question type
                        relevant_problems = [r for r in result_set['detailed_results'] 
                                           if r['subject'] == subject and r['question_type'] == qtype]
                        
                        if relevant_problems:
                            correct = sum(1 for p in relevant_problems if p['is_correct'])
                            total = len(relevant_problems)
                            accuracy = (correct / total) * 100
                        else:
                            accuracy = 0
                        
                        row.append(accuracy)
                accuracy_matrix.append(row)
            
            # Create professional consolidated heatmap
            plt.figure(figsize=(16, 8))
            sns.set_style("whitegrid")
            
            # Create heatmap with enhanced styling
            ax = sns.heatmap(accuracy_matrix, 
                           xticklabels=combined_categories,
                           yticklabels=methods,
                           annot=True, 
                           fmt='.1f',
                           cmap='RdYlGn',
                           center=50,
                           square=False,
                           linewidths=0.5,
                           cbar_kws={'label': 'Accuracy (%)', 'shrink': 0.8})
            
            # SURGICAL FIX: Add model name to title
            plt.title(f'Comprehensive Performance Analysis\nModel: {model_display}', 
                     fontsize=18, fontweight='bold', pad=20)
            plt.xlabel('Subject × Question Type Categories', fontsize=14, fontweight='bold')
            plt.ylabel('Methods', fontsize=14, fontweight='bold')
            
            # Enhanced styling
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.yticks(rotation=0, fontsize=12)
            
            # Add overall accuracy annotations for each method
            for i, result_set in enumerate(all_results):
                overall_acc = result_set['accuracy']
                ax.text(len(combined_categories) + 0.5, i + 0.5, f'{overall_acc:.1f}%', 
                       ha='center', va='center', fontweight='bold', fontsize=11,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
            
            # Add legend
            ax.text(len(combined_categories) + 0.5, -0.5, 'Overall\nAccuracy', 
                   ha='center', va='center', fontweight='bold', fontsize=10)
            
            plt.tight_layout()
            
            # Save with high quality
            filename = f"{model_alias}_master_heatmap_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()  # SURGICAL FIX: Memory cleanup
            
            print(f"📊 Master performance heatmap saved: {filename}")
            
        except Exception as e:
            print(f"⚠️ Failed to create master heatmap: {e}")
        finally:
            # SURGICAL FIX: Ensure cleanup even if error occurs
            plt.close('all')
            gc.collect()
    
    def _create_method_comparison_dashboard(self, all_results: List[Dict]):
        """OPTIMIZED: Create comprehensive method comparison dashboard with model name"""
        if not all_results:
            print("⚠️ No results provided for dashboard")
            return
            
        try:
            # Extract model name for filename and title
            model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
            model_display = self.model_name.split('/')[-1]
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create 2x2 dashboard
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. Overall Method Performance
            methods = []
            accuracies = []
            colors = [self._get_method_color(result_set['actual_method']) for result_set in all_results]
            
            for i, result_set in enumerate(all_results):
                method_name = result_set['actual_method'].replace('_', '-').title()
                methods.append(method_name)
                accuracies.append(result_set['accuracy'])
            
            bars = ax1.bar(methods, accuracies, color=colors)
            ax1.set_title(f'Overall Method Performance\nModel: {model_display}', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Accuracy (%)')
            ax1.set_ylim(0, max(70, max(accuracies) + 10))
            
            # Add value labels on bars
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
            
            # Highlight best method
            best_idx = accuracies.index(max(accuracies))
            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)
            
            # 2. Question Type Breakdown
            question_types = ['MCQ', 'MCQ(multiple)', 'Integer', 'Numeric']
            x = range(len(question_types))
            width = 0.8 / len(all_results)
            
            for i, result_set in enumerate(all_results):
                method_name = result_set['actual_method'].replace('_', '-').title()
                type_accs = []
                for qtype in question_types:
                    stats = result_set['results_by_type'].get(qtype, {'correct': 0, 'total': 0})
                    acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                    type_accs.append(acc)
                
                ax2.bar([j + i*width for j in x], type_accs, width, 
                       label=method_name, color=colors[i], alpha=0.8)
            
            ax2.set_title('Performance by Question Type', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Accuracy (%)')
            ax2.set_xlabel('Question Types')
            ax2.set_xticks([j + width * (len(all_results)-1) / 2 for j in x])
            ax2.set_xticklabels(question_types)
            ax2.legend(fontsize=10)
            ax2.set_ylim(0, 100)
            
            # 3. Subject Performance
            subjects = ['phy', 'chem', 'math']
            subject_names = {'phy': 'Physics', 'chem': 'Chemistry', 'math': 'Mathematics'}
            x_subj = range(len(subjects))
            
            for i, result_set in enumerate(all_results):
                method_name = result_set['actual_method'].replace('_', '-').title()
                subj_accs = []
                for subject in subjects:
                    subject_problems = [r for r in result_set['detailed_results'] if r['subject'] == subject]
                    if subject_problems:
                        correct = sum(1 for p in subject_problems if p['is_correct'])
                        total = len(subject_problems)
                        accuracy = (correct / total) * 100
                    else:
                        accuracy = 0
                    subj_accs.append(accuracy)
                
                ax3.bar([j + i*width for j in x_subj], subj_accs, width, 
                       label=method_name, color=colors[i], alpha=0.8)
            
            ax3.set_title('Performance by Subject', fontsize=14, fontweight='bold')
            ax3.set_ylabel('Accuracy (%)')
            ax3.set_xlabel('Subjects')
            ax3.set_xticks([j + width * (len(all_results)-1) / 2 for j in x_subj])
            ax3.set_xticklabels([subject_names[s] for s in subjects])
            ax3.legend(fontsize=10)
            ax3.set_ylim(0, 100)
            
            # 4. Summary Statistics
            best_method = methods[best_idx]
            best_accuracy = max(accuracies)
            accuracy_range = max(accuracies) - min(accuracies)
            
            summary_text = f"""PERFORMANCE SUMMARY:

Best Method: {best_method}
Best Accuracy: {best_accuracy:.1f}%
Range: {accuracy_range:.1f}%

Method Details:"""
            
            for method, acc in zip(methods, accuracies):
                summary_text += f"\n{method}: {acc:.1f}%"
            
            ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                    fontsize=11, va='top', ha='left', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))
            
            ax4.set_title('Summary & Statistics', fontsize=14, fontweight='bold')
            ax4.axis('off')
            
            plt.tight_layout()
            
            # Save visualization
            filename = f"{model_alias}_method_dashboard_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()  # SURGICAL FIX: Memory cleanup
            
            print(f"📊 Method comparison dashboard saved: {filename}")
            
        except Exception as e:
            print(f"⚠️ Failed to create method dashboard: {e}")
        finally:
            # SURGICAL FIX: Ensure cleanup even if error occurs
            plt.close('all')
            gc.collect()
    
    def _create_performance_analysis_plot(self, all_results: List[Dict]):
        """OPTIMIZED: Create comprehensive performance analysis plot with model name"""
        if not all_results:
            print("⚠️ No results provided for analysis plot")
            return
            
        try:
            # Extract model name for filename and title
            model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
            model_display = self.model_name.split('/')[-1]
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create analysis figure
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. Temperature vs Accuracy Analysis
            temps = []
            accuracies = []
            method_names = []
            colors = [self._get_method_color(result_set['actual_method']) for result_set in all_results]
            
            for result_set in all_results:
                temps.append(result_set['temperature'])
                accuracies.append(result_set['accuracy'])
                method_names.append(result_set['actual_method'].replace('_', '-').title())
            
            scatter = ax1.scatter(temps, accuracies, c=colors, s=200, alpha=0.7, edgecolors='black')
            for i, (temp, acc, method) in enumerate(zip(temps, accuracies, method_names)):
                ax1.annotate(method, (temp, acc), xytext=(5, 5), 
                           textcoords='offset points', fontsize=10, fontweight='bold')
            
            ax1.set_title(f'Temperature vs Accuracy Analysis\nModel: {model_display}', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Temperature')
            ax1.set_ylabel('Accuracy (%)')
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, max(accuracies) + 10)
            
            # 2. Accuracy Distribution by Category
            all_subjects = set()
            all_qtypes = set()
            for result_set in all_results:
                for result in result_set['detailed_results']:
                    all_subjects.add(result['subject'])
                    all_qtypes.add(result['question_type'])
            
            # Create distribution plot for question types
            type_data = {qtype: [] for qtype in sorted(all_qtypes)}
            for result_set in all_results:
                for qtype in sorted(all_qtypes):
                    stats = result_set['results_by_type'].get(qtype, {'correct': 0, 'total': 0})
                    acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                    type_data[qtype].append(acc)
            
            # Box plot for question type performance distribution
            box_data = [type_data[qtype] for qtype in sorted(all_qtypes)]
            box_plot = ax2.boxplot(box_data, labels=sorted(all_qtypes), patch_artist=True)
            
            # Color the boxes
            box_colors = ['#FFB6C1', '#98FB98', '#87CEEB', '#DDA0DD']
            for patch, color in zip(box_plot['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax2.set_title('Accuracy Distribution by Question Type', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Accuracy (%)')
            ax2.set_xlabel('Question Types')
            ax2.grid(True, alpha=0.3)
            
            # 3. Method Performance Radar Chart
            if len(all_results) <= 3:  # Only create radar for up to 3 methods
                categories = ['MCQ', 'MCQ(multiple)', 'Integer', 'Numeric']
                N = len(categories)
                
                # Compute angle for each axis
                angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
                angles += angles[:1]  # Complete the circle
                
                ax3 = plt.subplot(223, projection='polar')
                
                for i, result_set in enumerate(all_results):
                    method_name = result_set['actual_method'].replace('_', '-').title()
                    values = []
                    for cat in categories:
                        stats = result_set['results_by_type'].get(cat, {'correct': 0, 'total': 0})
                        acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                        values.append(acc)
                    
                    values += values[:1]  # Complete the circle
                    
                    method_color = self._get_method_color(result_set['actual_method'])
                    ax3.plot(angles, values, 'o-', linewidth=2, label=method_name, color=method_color)
                    ax3.fill(angles, values, alpha=0.25, color=method_color)
                
                ax3.set_xticks(angles[:-1])
                ax3.set_xticklabels(categories)
                ax3.set_ylim(0, 100)
                ax3.set_title('Method Performance Radar\n(Question Types)', fontsize=12, fontweight='bold', pad=20)
                ax3.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
                ax3.grid(True)
            else:
                # Alternative visualization for many methods
                ax3.text(0.5, 0.5, f'Radar Chart\n(Available for ≤3 methods)\nCurrent: {len(all_results)} methods', 
                        ha='center', va='center', transform=ax3.transAxes, fontsize=12,
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.7))
                ax3.set_title('Method Performance Radar', fontsize=14, fontweight='bold')
                ax3.axis('off')
            
            # 4. Detailed Performance Matrix
            matrix_text = "DETAILED PERFORMANCE MATRIX:\n\n"
            matrix_text += f"{'Method':<15} {'Overall':<8} {'MCQ':<6} {'MCQ(m)':<8} {'Int':<6} {'Num':<6}\n"
            matrix_text += "-" * 60 + "\n"
            
            for result_set in all_results:
                method = result_set['actual_method'].replace('_', '-')[:12]
                overall = f"{result_set['accuracy']:.1f}%"
                
                mcq_stats = result_set['results_by_type'].get('MCQ', {'correct': 0, 'total': 0})
                mcq_acc = f"{(mcq_stats['correct'] / mcq_stats['total'] * 100):.1f}%" if mcq_stats['total'] > 0 else "0%"
                
                mcqm_stats = result_set['results_by_type'].get('MCQ(multiple)', {'correct': 0, 'total': 0})
                mcqm_acc = f"{(mcqm_stats['correct'] / mcqm_stats['total'] * 100):.1f}%" if mcqm_stats['total'] > 0 else "0%"
                
                int_stats = result_set['results_by_type'].get('Integer', {'correct': 0, 'total': 0})
                int_acc = f"{(int_stats['correct'] / int_stats['total'] * 100):.1f}%" if int_stats['total'] > 0 else "0%"
                
                num_stats = result_set['results_by_type'].get('Numeric', {'correct': 0, 'total': 0})
                num_acc = f"{(num_stats['correct'] / num_stats['total'] * 100):.1f}%" if num_stats['total'] > 0 else "0%"
                
                matrix_text += f"{method:<15} {overall:<8} {mcq_acc:<6} {mcqm_acc:<8} {int_acc:<6} {num_acc:<6}\n"
            
            ax4.text(0.05, 0.95, matrix_text, transform=ax4.transAxes,
                    fontsize=10, va='top', ha='left', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
            
            ax4.set_title('Performance Matrix', fontsize=14, fontweight='bold')
            ax4.axis('off')
            
            plt.tight_layout()
            
            # Save visualization
            filename = f"{model_alias}_performance_analysis_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()  # SURGICAL FIX: Memory cleanup
            
            print(f"📊 Performance analysis plot saved: {filename}")
            
        except Exception as e:
            print(f"⚠️ Failed to create performance analysis plot: {e}")
        finally:
            # SURGICAL FIX: Ensure cleanup even if error occurs
            plt.close('all')
            gc.collect()
    
    def _create_comparison_visualization(self, results1: Dict, results2: Dict):
        """PRESERVED: Create comparison visualization for both methods with optimized memory management"""
        try:
            # Create the three essential optimized visualizations for comparison
            all_results = [results1, results2]
            
            # 1. Master Performance Heatmap
            self._create_master_performance_heatmap(all_results)
            
            # 2. Method Comparison Dashboard  
            self._create_method_comparison_dashboard(all_results)
            
            # 3. Performance Analysis Plot
            self._create_performance_analysis_plot(all_results)
            
            print("📊 Comparison visualizations created successfully")
            
        except Exception as e:
            print(f"⚠️ Comparison visualization failed: {e}")
        finally:
            # SURGICAL FIX: Memory cleanup
            plt.close('all')
            gc.collect()
    
    def _create_visualizations(self, correct: int, total: int, results_by_type: Dict, detailed_results: List[Dict]):
        """PRESERVED: Create single method visualizations with optimized memory management"""
        try:
            # Create results dictionary to match expected format
            results = {
                'correct': correct,
                'total': total,
                'accuracy': (correct / total * 100) if total > 0 else 0,
                'results_by_type': results_by_type,
                'detailed_results': detailed_results,
                'method': getattr(self, 'current_method', 'unknown'),
                'actual_method': getattr(self, 'current_method', 'unknown'),
                'temperature': getattr(self, 'temperature', 0.3)
            }
            
            all_results = [results]
            
            # Create the three essential optimized visualizations
            # 1. Master Performance Heatmap
            self._create_master_performance_heatmap(all_results)
            
            # 2. Method Comparison Dashboard
            self._create_method_comparison_dashboard(all_results)
            
            # 3. Performance Analysis Plot
            self._create_performance_analysis_plot(all_results)
            
            print("📊 Single method visualizations created successfully")
            
        except Exception as e:
            print(f"⚠️ Single method visualization failed: {e}")
        finally:
            # SURGICAL FIX: Memory cleanup
            plt.close('all')
            gc.collect()
    
    def _create_three_way_comparison_visualization(self, results_zero: Dict, results_few: Dict, results_cot: Dict):
        """OPTIMIZED: Create three-way comparison with only essential visualizations and model name"""
        try:
            # Create the three essential optimized visualizations
            all_results = [results_zero, results_few, results_cot]
            
            # 1. Master Performance Heatmap (replaces 3 separate subject heatmaps)
            self._create_master_performance_heatmap(all_results)
            
            # 2. Method Comparison Dashboard (replaces multiple comparison charts)
            self._create_method_comparison_dashboard(all_results)
            
            # 3. Performance Analysis Plot (replaces technique charts)
            self._create_performance_analysis_plot(all_results)
            
            print("📊 Three essential visualizations created successfully")
            
        except Exception as e:
            print(f"⚠️ Three-way comparison visualization failed: {e}")
        finally:
            # SURGICAL FIX: Final memory cleanup
            plt.close('all')
            gc.collect()
    
    def run_evaluation(self, dataset_path: str, max_problems: int = 20):
        """OPTIMIZED: Enhanced evaluation with memory management for large datasets"""
        print("\n" + "="*70)
        print("🚀 JEE EXPERT ENHANCED - COMPREHENSIVE INFINITY PROTECTION")
        print("="*70)
        print(f"🎯 MODEL: {self.model_name}")
        print(f"🎯 METHOD: {self.method}")
        
        # Handle method-specific temperature display
        if self.method == 'all':
            print(f"🎯 TEMPERATURES: Zero-shot={self.temperature}, Few-shot={self.temp_few_shot}, CoT={self.temp_cot}")
        elif self.method == 'both':
            print(f"🎯 TEMPERATURES: Zero-shot={self.temperature}, CoT={self.temp_cot}")
        else:
            if self.method == 'cot':
                current_temp = self.temp_cot
            elif self.method == 'few_shot':
                current_temp = self.temp_few_shot
            else:
                current_temp = self.temperature
            print(f"🎯 TEMPERATURE: {current_temp}")
        
        print("🎯 APPROACH: Direct dataset.json field access (no mapping)")
        print("🎯 TARGET: 40-55% accuracy improvement over baseline")
        print("🎯 TOKENS: 1024 (OPTIMIZED for speed and memory)")
        print("🎯 MEMORY: Optimized for 120+ questions on Kaggle/Colab")
        print("🎯 PROTECTION: Complete infinity/NaN crash protection (6 locations)")
        
        # Display few-shot status
        if self.method in ['few_shot', 'both', 'all']:
            if self.few_shot_available:
                print(f"🎯 FEW-SHOT EXAMPLES: ✅ Loaded from {self.few_shot_examples_path}")
            else:
                print(f"🎯 FEW-SHOT EXAMPLES: ❌ Not available, will fallback to zero-shot")
        
        print("="*70)
        
        # Load model and dataset (preserved)
        self.load_model()
        self._monitor_memory("After model loading")
        
        problems = self.load_dataset(dataset_path, max_problems)
        
        if not problems:
            return
        
        # Handle sequential execution based on method
        if self.method == 'all':
            # Three-way comparison: zero-shot + few-shot + CoT
            results_zero_shot = self._run_single_evaluation(problems, 'zero_shot', 'ZERO-SHOT')
            results_few_shot = self._run_single_evaluation(problems, 'few_shot', 'FEW-SHOT')
            results_cot = self._run_single_evaluation(problems, 'cot', 'CHAIN-OF-THOUGHT')
            
            # Print three-way comparison
            self._print_three_way_comparison(results_zero_shot, results_few_shot, results_cot)
            
            # Save all results with method-specific filenames
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
            
            # Save zero-shot results
            zero_shot_file = f"{model_alias}_zero_shot_temp{self.temperature}_{timestamp}.json"
            try:
                with open(zero_shot_file, 'w', encoding='utf-8') as f:
                    json.dump(results_zero_shot['detailed_results'], f, indent=2, ensure_ascii=False)
                print(f"\n💾 Zero-shot results saved to: {zero_shot_file}")
            except Exception as e:
                print(f"❌ Failed to save zero-shot results: {e}")
            
            # Save few-shot results (using actual method name for clarity)
            actual_few_method = results_few_shot.get('actual_method', 'few_shot')
            few_shot_file = f"{model_alias}_{actual_few_method}_temp{self.temp_few_shot}_{timestamp}.json"
            try:
                with open(few_shot_file, 'w', encoding='utf-8') as f:
                    json.dump(results_few_shot['detailed_results'], f, indent=2, ensure_ascii=False)
                print(f"💾 Few-shot results saved to: {few_shot_file}")
            except Exception as e:
                print(f"❌ Failed to save few-shot results: {e}")
            
            # Save CoT results  
            cot_file = f"{model_alias}_cot_temp{self.temp_cot}_{timestamp}.json"
            try:
                with open(cot_file, 'w', encoding='utf-8') as f:
                    json.dump(results_cot['detailed_results'], f, indent=2, ensure_ascii=False)
                print(f"💾 CoT results saved to: {cot_file}")
            except Exception as e:
                print(f"❌ Failed to save CoT results: {e}")
            
            # OPTIMIZED: Create only 3 essential visualizations instead of 5-6
            self._create_three_way_comparison_visualization(results_zero_shot, results_few_shot, results_cot)
            self._monitor_memory("After three-way visualizations")
            
        elif self.method == 'both':
            # Two-way comparison: zero-shot vs CoT (backward compatibility)
            results_zero_shot = self._run_single_evaluation(problems, 'zero_shot', 'ZERO-SHOT')
            results_cot = self._run_single_evaluation(problems, 'cot', 'CHAIN-OF-THOUGHT')
            
            # Print comparison
            self._print_comparison(results_zero_shot, results_cot)
            
            # Save both results with method-specific filenames
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
            
            # Save zero-shot results
            zero_shot_file = f"{model_alias}_zero_shot_temp{self.temperature}_{timestamp}.json"
            try:
                with open(zero_shot_file, 'w', encoding='utf-8') as f:
                    json.dump(results_zero_shot['detailed_results'], f, indent=2, ensure_ascii=False)
                print(f"\n💾 Zero-shot results saved to: {zero_shot_file}")
            except Exception as e:
                print(f"❌ Failed to save zero-shot results: {e}")
            
            # Save CoT results  
            cot_file = f"{model_alias}_cot_temp{self.temp_cot}_{timestamp}.json"
            try:
                with open(cot_file, 'w', encoding='utf-8') as f:
                    json.dump(results_cot['detailed_results'], f, indent=2, ensure_ascii=False)
                print(f"💾 CoT results saved to: {cot_file}")
            except Exception as e:
                print(f"❌ Failed to save CoT results: {e}")
            
            # PRESERVED: Create comparison visualization for 'both' method
            self._create_comparison_visualization(results_zero_shot, results_cot)
            
        else:
            # Run single method evaluation
            method_labels = {
                'zero_shot': 'ZERO-SHOT',
                'few_shot': 'FEW-SHOT', 
                'cot': 'CHAIN-OF-THOUGHT'
            }
            method_label = method_labels.get(self.method, self.method.upper())
            results = self._run_single_evaluation(problems, self.method, method_label)
            
            # Print results (preserved format)
            self._print_results(results['correct'], results['total'], results['results_by_type'])
            
            # Save detailed results
            self._save_results(results['detailed_results'])
            
            # PRESERVED: Create visualizations for single method
            self._create_visualizations(results['correct'], results['total'], results['results_by_type'], results['detailed_results'])
        
        # SURGICAL FIX: Enhanced cleanup for large datasets
        self._cleanup()
    
    def _print_results(self, correct: int, total: int, results_by_type: Dict):
        """Preserved results printing"""
        print("\n" + "="*70)
        print("📊 ENHANCED JEE EXPERT RESULTS")
        print("="*70)
        
        overall_accuracy = (correct / total * 100) if total > 0 else 0
        print(f"🎯 OVERALL ACCURACY: {correct}/{total} = {overall_accuracy:.1f}%")
        
        print(f"\n📋 BY QUESTION TYPE:")
        for qtype, stats in results_by_type.items():
            if stats['total'] > 0:
                accuracy = (stats['correct'] / stats['total']) * 100
                print(f"   {qtype:12}: {stats['correct']}/{stats['total']} = {accuracy:.1f}%")
    
    def _save_results(self, detailed_results: List[Dict]):
        """Enhanced results saving with method-specific naming"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_alias = self.model_name.split('/')[-1].replace('-', '_').lower()
        
        # Generate method-specific filename using actual method used
        if hasattr(self, 'current_method') and self.current_method:
            if self.current_method == 'cot':
                current_temp = self.temp_cot
            elif self.current_method == 'few_shot':
                current_temp = self.temp_few_shot
            else:
                current_temp = self.temperature
            filename = f"{model_alias}_{self.current_method}_temp{current_temp}_{timestamp}.json"
        else:
            filename = f"{model_alias}_results_{timestamp}.json"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, indent=2, ensure_ascii=False)
            print(f"\n💾 Results saved to: {filename}")
            return filename
        except Exception as e:
            print(f"❌ Failed to save results: {e}")
            return None
    
    def _cleanup(self):
        """OPTIMIZED: Enhanced cleanup for large datasets with robust error handling"""
        try:
            # Model cleanup
            if hasattr(self, 'model') and self.model is not None:
                del self.model
                self.model = None
                
            if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            
            # SURGICAL FIX: Enhanced memory cleanup for large datasets
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()  # Ensure all GPU operations complete
                    torch.cuda.ipc_collect()  # Additional CUDA cleanup
                except Exception as cuda_error:
                    print(f"⚠️ CUDA cleanup warning: {cuda_error}")
            
            # Matplotlib cleanup
            try:
                plt.close('all')  # SURGICAL FIX: Close all matplotlib figures
            except Exception as plt_error:
                print(f"⚠️ Matplotlib cleanup warning: {plt_error}")
            
            # Python garbage collection
            try:
                gc.collect()      # SURGICAL FIX: Force garbage collection
            except Exception as gc_error:
                print(f"⚠️ Garbage collection warning: {gc_error}")
            
            print("✅ Enhanced memory cleanup completed (optimized for large datasets)")
            
        except Exception as e:
            print(f"⚠️ Cleanup warning: {e}")
            # Ensure basic cleanup even if errors occur
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                plt.close('all')
                gc.collect()
            except:
                pass


def main():
    """Main execution function with CLI temperature control and method selection including few-shot"""
    parser = argparse.ArgumentParser(description='JEE Expert Enhanced with CoT + Few-Shot Support and Dynamic Temperature Control - SURGICAL FIXES v2')
    parser.add_argument('--temperature', type=float, default=0.3, 
                        help='Temperature for zero-shot generation (default: 0.3)')
    parser.add_argument('--temp_cot', type=float, default=0.5,
                        help='Temperature for CoT generation (default: 0.5)')
    parser.add_argument('--temp_few_shot', type=float, default=0.2,
                        help='Temperature for few-shot generation (default: 0.2)')
    parser.add_argument('--method', type=str, default='zero_shot', 
                        choices=['zero_shot', 'cot', 'few_shot', 'both', 'all'],
                        help='Method: zero_shot, cot, few_shot, both (zero+cot), or all (zero+few+cot) (default: zero_shot)')
    parser.add_argument('--max_examples', type=int, default=1,
                        help='Maximum number of few-shot examples per question (default: 1)')
    parser.add_argument('--few_shot_examples', type=str, default='few_shot_examples.json',
                        help='Path to few-shot examples file (default: few_shot_examples.json)')
    parser.add_argument('--dataset', type=str, default='dataset.json',
                        help='Path to dataset file (default: dataset.json)')
    parser.add_argument('--max_problems', type=int, default=20,
                        help='Maximum number of problems to evaluate (default: 20)')
    parser.add_argument('--model_name', type=str, default='mistralai/Mistral-7B-Instruct-v0.3',
                        help='HuggingFace model name to use (default: mistralai/Mistral-7B-Instruct-v0.3)')
    
    args = parser.parse_args()
    
    print(f"🎯 Method: {args.method}")
    print(f"🎯 Model: {args.model_name}")
    print(f"🎯 Zero-shot temperature: {args.temperature}")
    print(f"🎯 CoT temperature: {args.temp_cot}")
    print(f"🎯 Few-shot temperature: {args.temp_few_shot}")
    print(f"🎯 Max examples: {args.max_examples}")
    print(f"🎯 Few-shot examples: {args.few_shot_examples}")
    print(f"🎯 Dataset: {args.dataset}")
    print(f"🎯 Max problems: {args.max_problems}")
    print(f"🎯 SURGICAL FIXES v2: Enhanced extraction and validation applied")
    
    try:
        evaluator = JEEExpertEnhanced(
            temperature=args.temperature, 
            method=args.method, 
            temp_cot=args.temp_cot,
            temp_few_shot=args.temp_few_shot,
            max_examples=args.max_examples,
            few_shot_examples_path=args.few_shot_examples,
            model_name=args.model_name
        )
        
        # Run evaluation
        evaluator.run_evaluation(args.dataset, max_problems=args.max_problems)
        
    except ValueError as e:
        print(f"❌ Parameter validation error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
