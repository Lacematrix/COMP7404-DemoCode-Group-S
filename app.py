import torch
import numpy as np
import gradio as gr
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import time
import re
import html

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
file_path = '/userhome/cs/u3651279/data/vllm/LLaDA-8B-Instruct'
# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(file_path, trust_remote_code=True)
model = AutoModel.from_pretrained(file_path, trust_remote_code=True, 
                                  torch_dtype=torch.bfloat16).to(device)

# Constants
MASK_TOKEN = "[MASK]"
MASK_ID = 126336  # The token ID of [MASK] in LLaDA
PENDING_REPLY_TEXT = "Thinking..."
PENDING_MARKER = "<span style='display:none'>__PENDING__</span>"

def parse_constraints(constraints_text):
    """Parse constraints in format: 'position:word, position:word, ...'"""
    constraints = {}
    if not constraints_text:
        return constraints
        
    parts = constraints_text.split(',')
    for part in parts:
        if ':' not in part:
            continue
        pos_str, word = part.split(':', 1)
        try:
            pos = int(pos_str.strip())
            word = word.strip()
            if word and pos >= 0:
                constraints[pos] = word
        except ValueError:
            continue
    
    return constraints

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature <= 0:
        return logits
        
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

def generate_response_with_visualization(model, tokenizer, device, messages, gen_length=64, steps=32, 
                                         constraints=None, temperature=0.0, cfg_scale=0.0, block_length=32,
                                         remasking='low_confidence'):
    """
    Generate text with LLaDA model with visualization using the same sampling as in generate.py
    
    Args:
        messages: List of message dictionaries with 'role' and 'content'
        gen_length: Length of text to generate
        steps: Number of denoising steps
        constraints: Dictionary mapping positions to words
        temperature: Sampling temperature
        cfg_scale: Classifier-free guidance scale
        block_length: Block length for semi-autoregressive generation
        remasking: Remasking strategy ('low_confidence' or 'random')
        
    Returns:
        List of visualization states showing the progression and final text
    """
    
    # Process constraints
    if constraints is None:
        constraints = {}
        
    # Convert any string constraints to token IDs
    processed_constraints = {}
    for pos, word in constraints.items():
        tokens = tokenizer.encode(" " + word, add_special_tokens=False)
        for i, token_id in enumerate(tokens):
            processed_constraints[pos + i] = token_id
    
    # Prepare the prompt using chat template
    chat_input = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(chat_input)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    
    # For generation
    prompt_length = input_ids.shape[1]
    
    # Initialize the sequence with masks for the response part
    x = torch.full((1, prompt_length + gen_length), MASK_ID, dtype=torch.long).to(device)
    x[:, :prompt_length] = input_ids.clone()
    
    # Initialize visualization states for the response part
    visualization_states = []
    
    # Add initial state (all masked)
    initial_state = [(MASK_TOKEN, "#444444") for _ in range(gen_length)]
    visualization_states.append(initial_state)
    
    # Apply constraints to the initial state
    for pos, token_id in processed_constraints.items():
        absolute_pos = prompt_length + pos
        if absolute_pos < x.shape[1]:
            x[:, absolute_pos] = token_id
    
    # Mark prompt positions to exclude them from masking during classifier-free guidance
    prompt_index = (x != MASK_ID)
    
    # Ensure block_length is valid
    if block_length > gen_length:
        block_length = gen_length
    
    # Calculate number of blocks
    num_blocks = gen_length // block_length
    if gen_length % block_length != 0:
        num_blocks += 1
    
    # Adjust steps per block
    steps_per_block = steps // num_blocks
    if steps_per_block < 1:
        steps_per_block = 1
    
    # Track the current state of x for visualization
    current_x = x.clone()

    # Process each block
    for num_block in range(num_blocks):
        # Calculate the start and end indices for the current block
        block_start = prompt_length + num_block * block_length
        block_end = min(prompt_length + (num_block + 1) * block_length, x.shape[1])
        
        # Get mask indices for the current block
        block_mask_index = (x[:, block_start:block_end] == MASK_ID)
        
        # Skip if no masks in this block
        if not block_mask_index.any():
            continue
        
        # Calculate number of tokens to unmask at each step
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)
        
        # Process each step
        for i in range(steps_per_block):
            # Get all mask positions in the current sequence
            mask_index = (x == MASK_ID)
            
            # Skip if no masks
            if not mask_index.any():
                break
            
            # Apply classifier-free guidance if enabled
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = MASK_ID
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits
            
            # Apply Gumbel noise for sampling
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            
            # Calculate confidence scores for remasking
            if remasking == 'low_confidence':
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(f"Remasking strategy '{remasking}' not implemented")
            
            # Don't consider positions beyond the current block
            x0_p[:, block_end:] = -float('inf')
            
            # Apply predictions where we have masks
            old_x = x.clone()
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -float('inf'))
            
            # Select tokens to unmask based on confidence
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                # Only consider positions within the current block for unmasking
                block_confidence = confidence[j, block_start:block_end]
                if i < steps_per_block - 1:  # Not the last step
                    # Take top-k confidences
                    _, select_indices = torch.topk(block_confidence, 
                                                  k=min(num_transfer_tokens[j, i].item(), 
                                                       block_confidence.numel()))
                    # Adjust indices to global positions
                    select_indices = select_indices + block_start
                    transfer_index[j, select_indices] = True
                else:  # Last step - unmask everything remaining
                    transfer_index[j, block_start:block_end] = mask_index[j, block_start:block_end]
            
            # Apply the selected tokens
            x = torch.where(transfer_index, x0, x)
            
            # Ensure constraints are maintained
            for pos, token_id in processed_constraints.items():
                absolute_pos = prompt_length + pos
                if absolute_pos < x.shape[1]:
                    x[:, absolute_pos] = token_id
            
            # Create visualization state only for the response part
            current_state = []
            for i in range(gen_length):
                pos = prompt_length + i  # Absolute position in the sequence
                
                if x[0, pos] == MASK_ID:
                    # Still masked
                    current_state.append((MASK_TOKEN, "#444444"))  # Dark gray for masks
                    
                elif old_x[0, pos] == MASK_ID:
                    # Newly revealed in this step
                    token = tokenizer.decode([x[0, pos].item()], skip_special_tokens=True)
                    # Color based on confidence
                    confidence = float(x0_p[0, pos].cpu())
                    if confidence < 0.3:
                        color = "#FF6666"  # Light red
                    elif confidence < 0.7:
                        color = "#FFAA33"  # Orange
                    else:
                        color = "#66CC66"  # Light green
                        
                    current_state.append((token, color))
                    
                else:
                    # Previously revealed
                    token = tokenizer.decode([x[0, pos].item()], skip_special_tokens=True)
                    current_state.append((token, "#6699CC"))  # Light blue
            
            visualization_states.append(current_state)
    
    # Extract final text (just the assistant's response)
    response_tokens = x[0, prompt_length:]
    final_text = tokenizer.decode(response_tokens, 
                               skip_special_tokens=True,
                               clean_up_tokenization_spaces=True)
    
    return visualization_states, final_text

css = '''
@import url("https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap");

:root {
    --bg-start: #eef6ff;
    --bg-end: #fff8ee;
    --card: #ffffff;
    --ink: #1f2a37;
    --muted: #5a6b80;
    --line: #dbe5f0;
    --brand: #0ea5a8;
    --brand-strong: #0b8b8f;
    --accent: #f59e0b;
}

.gradio-container {
    font-family: "Manrope", "Segoe UI", sans-serif;
    color: var(--ink);
    background:
        radial-gradient(circle at 12% 5%, #d8f7fb 0%, transparent 36%),
        radial-gradient(circle at 88% 8%, #ffe7c2 0%, transparent 34%),
        linear-gradient(160deg, var(--bg-start), var(--bg-end));
}

#app-title h1,
#app-title h2,
#app-title h3,
#app-title p {
    margin: 0;
}

#app-title {
    background: linear-gradient(130deg, #ffffffcc, #f8fdffcc);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
}

#chat-column,
#control-column {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 14px;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.05);
}

#chatbot {
    border: 1px solid #e4edf5;
    border-radius: 16px;
    overflow: hidden;
}

#chatbot .message {
    line-height: 1.5;
}

#chatbot .denoise-title {
    font-weight: 700;
    margin-bottom: 8px;
}

#chatbot .denoise-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 6px;
}

#chatbot .denoise-token {
    font-family: "Space Grotesk", "Menlo", monospace;
    font-size: 11px;
    line-height: 1;
    border-radius: 8px;
    padding: 4px 7px;
    color: #0f172a;
    border: 1px solid rgba(15, 23, 42, 0.1);
}

#user-input textarea {
    font-size: 15px;
}

#send-btn {
    min-height: 46px;
    font-weight: 700;
    letter-spacing: 0.2px;
}

#send-btn button {
    background: linear-gradient(120deg, var(--brand), var(--brand-strong));
    border: none;
}

#vis-panel {
    border: 1px dashed #c8d8e8;
    border-radius: 14px;
}

.category-legend {
    display: none;
}

@media (max-width: 980px) {
    #chatbot {
        min-height: 54vh;
    }

    #send-btn {
        width: 100%;
    }
}

@media (max-width: 640px) {
    .gradio-container {
        padding-left: 10px !important;
        padding-right: 10px !important;
    }

    #app-title {
        padding: 14px;
    }

    #chat-column,
    #control-column {
        padding: 10px;
        border-radius: 14px;
    }

    #chatbot {
        min-height: 50vh;
    }

      #chat-column .gr-group .gr-row {
          flex-direction: column;
      }

      #send-btn {
          width: 100%;
      }
}
'''
def create_chatbot_demo():
    with gr.Blocks() as demo:
        gr.Markdown(
                """
                ### LLaDA Mobile Chat Lab
                Diffusion-based chat experience with live denoising visualization.
                """,
                elem_id="app-title"
        )
        
        # STATE MANAGEMENT
        chat_history = gr.State([])
        
        # UI COMPONENTS
        with gr.Row():
            with gr.Column(scale=3, min_width=320, elem_id="chat-column"):
                chatbot_ui = gr.Chatbot(
                    label="Conversation",
                    show_label=False,
                    height="68vh",
                    min_height=360,
                    layout="bubble",
                    group_consecutive_messages=False,
                    sanitize_html=False,
                    placeholder="Ask anything to start the conversation.",
                    elem_id="chatbot",
                )
                
                # Message input
                with gr.Group():
                    with gr.Row():
                        user_input = gr.Textbox(
                            label="Your Message", 
                            placeholder="Type your message here...",
                            show_label=False,
                            lines=2,
                            max_lines=6,
                            elem_id="user-input"
                        )
                        send_btn = gr.Button("Send", variant="primary", elem_id="send-btn")
                
                constraints_input = gr.Textbox(
                    label="Word Constraints", 
                    info="This model allows for placing specific words at specific positions using 'position:word' format. Example: 1st word once, 6th word 'upon' and 11th word 'time', would be: '0:Once, 5:upon, 10:time",
                    placeholder="0:Once, 5:upon, 10:time",
                    value=""
                )
            with gr.Column(scale=2, min_width=280, elem_id="control-column"):
                output_vis = gr.HighlightedText(
                    label="Denoising Process Visualization",
                    combine_adjacent=False,
                    show_legend=True,
                    elem_id="vis-panel",
                )
        
        # Advanced generation settings
        with gr.Accordion("Generation Settings", open=False):
            with gr.Row():
                gen_length = gr.Slider(
                    minimum=16, maximum=128, value=64, step=8,
                    label="Generation Length"
                )
                steps = gr.Slider(
                    minimum=8, maximum=64, value=32, step=4,
                    label="Denoising Steps"
                )
            with gr.Row():
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.0, step=0.1,
                    label="Temperature"
                )
                cfg_scale = gr.Slider(
                    minimum=0.0, maximum=2.0, value=0.0, step=0.1,
                    label="CFG Scale"
                )
            with gr.Row():
                block_length = gr.Slider(
                    minimum=8, maximum=128, value=32, step=8,
                    label="Block Length"
                )
                remasking_strategy = gr.Radio(
                    choices=["low_confidence", "random"],
                    value="low_confidence",
                    label="Remasking Strategy"
                )
            with gr.Row():
                visualization_delay = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.1, step=0.1,
                    label="Visualization Delay (seconds)"
                )
        
        # Current response text box (hidden)
        current_response = gr.Textbox(
            label="Current Response",
            placeholder="The assistant's response will appear here...",
            lines=3,
            visible=False
        )
        
        # Clear button
        clear_btn = gr.Button("Clear Conversation")
        
        # HELPER FUNCTIONS
        def add_message(history, role, content):
            """Append one message dict in Gradio messages format."""
            history = history.copy()
            history.append({"role": role, "content": content})
            return history

        def make_pending_content(body_text):
            """Wrap pending assistant content with an internal marker."""
            return f"{PENDING_MARKER}{body_text}"

        def is_pending_message(msg):
            """Check whether a message is the active pending assistant bubble."""
            if msg.get("role") != "assistant":
                return False
            content = msg.get("content")
            return isinstance(content, str) and content.startswith(PENDING_MARKER)

        def remove_pending_messages(history):
            """Drop stale pending assistant placeholders from history."""
            return [
                msg for msg in history
                if not is_pending_message(msg)
            ]

        def find_last_pending_index(history):
            """Find the index of the newest pending assistant placeholder."""
            for idx in range(len(history) - 1, -1, -1):
                msg = history[idx]
                if is_pending_message(msg):
                    return idx
            return None

        def update_message_at(history, index, role, content):
            """Safely replace one message by index, or append if index is unavailable."""
            history = history.copy()
            if index is not None and 0 <= index < len(history):
                history[index] = {"role": role, "content": content}
            else:
                history.append({"role": role, "content": content})
            return history

        def render_state_in_bubble(state, current_step, total_steps):
            """Render one denoising state as HTML for chatbot bubble."""
            preview_tokens = state[:48]
            token_html = []
            for token, color in preview_tokens:
                if token == MASK_TOKEN:
                    shown = "__"
                else:
                    shown = token.replace("\n", " ").strip() or "_"
                shown = html.escape(shown[:18])
                token_html.append(
                    f"<span class='denoise-token' style='background:{color};'>{shown}</span>"
                )

            return (
                "<div class='denoise-title'>"
                f"Thinking... step {current_step}/{total_steps}" 
                "</div>"
                "<div class='denoise-grid'>"
                + "".join(token_html)
                + "</div>"
            )
            
        def user_message_submitted(message, history, gen_length, steps, constraints, delay):
            """Process a submitted user message"""
            # Skip empty messages
            if not message.strip():
                # Return current state unchanged
                history_for_display = history.copy()
                return history, history_for_display, "", [], ""

            # Cleanup stale pending placeholders from previous interrupted runs.
            history = remove_pending_messages(history)
                
            # Add user message to history
            history = add_message(history, "user", message)
            history = add_message(history, "assistant", make_pending_content(PENDING_REPLY_TEXT))
            
            # Format for display - temporarily show user message with empty response
            history_for_display = history.copy()
            
            # Clear the input
            message_out = ""
            
            # Return immediately to update UI with user message
            return history, history_for_display, message_out, [], ""
            
        def bot_response(history, gen_length, steps, constraints, delay, temperature, cfg_scale, block_length, remasking):
            """Generate bot response for the latest message"""
            if not history:
                return history, history, [], ""

            # Ignore accidental triggers that are not tied to a fresh user message.
            if history[-1].get("role") == "assistant" and not is_pending_message(history[-1]):
                return history, history, [], ""
            
            try:
                pending_idx = find_last_pending_index(history)

                # Exclude pending placeholder from model input.
                if pending_idx is not None:
                    messages = [msg for i, msg in enumerate(history) if i != pending_idx]
                else:
                    messages = history.copy()
                
                # Parse constraints
                parsed_constraints = parse_constraints(constraints)
                
                # Generate response with visualization
                vis_states, response_text = generate_response_with_visualization(
                    model, tokenizer, device, 
                    messages, 
                    gen_length=gen_length, 
                    steps=steps,
                    constraints=parsed_constraints,
                    temperature=temperature,
                    cfg_scale=cfg_scale,
                    block_length=block_length,
                    remasking=remasking
                )

                # Stream denoising visualization in the pending assistant bubble.
                stream_history = history.copy()
                total_steps = max(1, len(vis_states) - 1)
                for step_idx, state in enumerate(vis_states):
                    if step_idx > 0:
                        time.sleep(delay)
                    bubble_html = render_state_in_bubble(state, step_idx, total_steps)
                    stream_history = update_message_at(
                        stream_history,
                        pending_idx,
                        "assistant",
                        make_pending_content(bubble_html)
                    )
                    yield stream_history, stream_history, state, ""

                # Replace pending bubble with final answer text.
                final_history = update_message_at(stream_history, pending_idx, "assistant", response_text)
                yield final_history, final_history, vis_states[-1] if vis_states else [], response_text
                    
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                print(error_msg)
                
                # Show error in visualization
                error_vis = [(error_msg, "red")]
                
                # Replace pending bubble with error text.
                pending_idx = find_last_pending_index(history)
                history = update_message_at(history, pending_idx, "assistant", error_msg)

                yield history, history, error_vis, error_msg
        
        def clear_conversation():
            """Clear the conversation history"""
            return [], [], "", []
        
        # EVENT HANDLERS
        
        # Clear button handler
        clear_btn.click(
            fn=clear_conversation,
            inputs=[],
            outputs=[chat_history, chatbot_ui, current_response, output_vis]
        )
        
        # User message submission flow (2-step process)
        # Step 1: Add user message to history and update UI
        msg_submit = user_input.submit(
            fn=user_message_submitted,
            inputs=[user_input, chat_history, gen_length, steps, constraints_input, visualization_delay],
            outputs=[chat_history, chatbot_ui, user_input, output_vis, current_response]
        )
        
        # Also connect the send button
        send_click = send_btn.click(
            fn=user_message_submitted,
            inputs=[user_input, chat_history, gen_length, steps, constraints_input, visualization_delay],
            outputs=[chat_history, chatbot_ui, user_input, output_vis, current_response]
        )
        
        # Step 2: Generate bot response
        # This happens after the user message is displayed
        msg_submit.then(
            fn=bot_response,
            inputs=[
                chat_history, gen_length, steps, constraints_input, 
                visualization_delay, temperature, cfg_scale, block_length,
                remasking_strategy
            ],
            outputs=[chat_history, chatbot_ui, output_vis, current_response]
        )
        
        send_click.then(
            fn=bot_response,
            inputs=[
                chat_history, gen_length, steps, constraints_input, 
                visualization_delay, temperature, cfg_scale, block_length,
                remasking_strategy
            ],
            outputs=[chat_history, chatbot_ui, output_vis, current_response]
        )
        
    return demo

# Launch the demo
if __name__ == "__main__":
    demo = create_chatbot_demo()
    demo.queue().launch(share=True, css=css)
