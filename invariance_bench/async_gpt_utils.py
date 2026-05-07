import asyncio
import os
import time
import json

import openai
from openai import OpenAI, AsyncOpenAI
import backoff


class ProgressLog:
    def __init__(self, total, task_name=""):
        self.total = total
        self.done = 0
        self.task_name = task_name
        

    def increment(self):
        self.done = self.done + 1

    def __repr__(self):
        return f"<openai> {self.task_name}: done runs {self.done}/{self.total}."

class AsyncOpenAIWrapper:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
    ):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}

    def _build_messages(self, content: str) -> list[dict]:
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": content})
        return messages

    @backoff.on_exception(backoff.expo, (openai.RateLimitError, TypeError, json.decoder.JSONDecodeError))
    async def get_completion(self, content, semaphore, progress_log):
        async with semaphore:
            await asyncio.sleep(1)
            kwargs: dict = {
                "messages": self._build_messages(content),
                "model": self.model,
            }
            if self.max_tokens is not None:
                kwargs["max_tokens"] = self.max_tokens
            if self.extra_body:
                kwargs["extra_body"] = self.extra_body
            chat_completion = await self.client.chat.completions.create(**kwargs)
        progress_log.increment()
        print(progress_log)
        return chat_completion.choices[0].message.content


    async def get_completion_list(self, content_list, max_parallel_calls):
        semaphore = asyncio.Semaphore(value=max_parallel_calls)
        progress_log = ProgressLog(len(content_list))

        return await asyncio.gather(*[self.get_completion(content, semaphore, progress_log) for content in content_list])
    
    
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, TypeError))
    async def get_vision_completion(self, img_base64: str, prompt: str, semaphore, progress_log):
        async with semaphore:
            await asyncio.sleep(1)
            try:
                chat_completion = await self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    model=self.model,
                )
                progress_log.increment()
                print(progress_log)
                return chat_completion
            except Exception as e:
                print(e)
                return None

    async def get_vision_completion_list(self, img_base64_list, prompt_list, max_parallel_calls, task_name=""):
        semaphore = asyncio.Semaphore(value=max_parallel_calls)
        progress_log = ProgressLog(len(prompt_list), task_name=task_name)

        return await asyncio.gather(*[self.get_vision_completion(img_base64, prompt, semaphore, progress_log) 
                                      for img_base64, prompt in zip(img_base64_list, prompt_list)])