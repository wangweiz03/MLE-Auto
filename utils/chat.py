import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk

class OpenAILLMProvider:
    def __init__(self, api_key=None, base_url=None, model=None, tools=[], stream=True):
        load_dotenv(override=True)
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_API_BASE")
        self.model = model or os.getenv("MODEL")
        self.stream = stream
        
        self.llm = ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            max_tokens=20000
        ).bind_tools(tools)
        
        self.outlen = 200
        
    def query(self, prompts):
        try:
            if not self.stream:
                response = self.llm.invoke(prompts)
                message = response.content
                print(f"\n✅ {self.model} 响应成功!")
                print(message[:self.outlen]+"..." if len(message)>self.outlen else message)
                return response
            
            print(f"\n🚀 {self.model} 正在生成回答：\n" + "-"*30)
            full_response = None
            for chunk in self.llm.stream(prompts):
                if chunk.content:
                    print(chunk.content, end="", flush=True)
                if full_response is None:
                    full_response = chunk
                else:
                    full_response += chunk
            print(f"\n✅ {self.model} 响应成功!")
            return full_response

        except Exception as e:
            error_msg = str(e).lower()
            print(f"\n❌ 调用 {self.model} 时出错: {e}")
            
            if "rate limit" in error_msg or "429" in error_msg:
                raise Exception("LLM API error: rate limit exceeded")
            elif "authentication" in error_msg or "401" in error_msg:
                raise Exception("LLM API error: invalid API Key")
            elif "not found" in error_msg or "404" in error_msg:
                raise Exception(f"LLM API error: model '{self.model}' not found")
            elif "timeout" in error_msg:
                raise Exception("LLM API error: request timed out")
            elif "connection" in error_msg:
                raise Exception("LLM API error: connection failed")
            elif "403" in error_msg:
                raise Exception("LLM API error: insufficient balance")
            else:
                raise Exception(f"LLM API error: {e}")