from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import re

import scrapy
import trafilatura

from src.config import get_config
from src.elasticsearch.client import TicketElasticsearchClient
from src.items import TicketItem
from src.scraper.auth import fetch_session_cookies
from src.scraper.cleaner import clean_ticket_text


class PageskipSpider(scrapy.Spider):
    name = "pageskip_spider"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = get_config()
        self.allowed_domains = self.cfg.scraper.allowed_domains

        es = TicketElasticsearchClient(self.cfg.elasticsearch)
        try:
            self.known_urls = es.fetch_known_urls()
        finally:
            es.close()

        with ThreadPoolExecutor(max_workers=1) as executor:
            self.auth_cookies = executor.submit(
                fetch_session_cookies, self.cfg.scraper
            ).result()

    async def start(self):
        yield scrapy.Request(
            url=self.cfg.scraper.start_url,
            method="POST",
            body=self.cfg.scraper.request_payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            cookies=self.auth_cookies,
            meta={"cookiejar": 1},
            callback=self.parse,
            dont_filter=True,
        )

    def parse(self, response):
        ticket_hrefs = set(
            response.xpath(
                '//a[contains(@href, "tiquetDetallDadesGenerals?requirementId=")]/@href'
            ).getall()
        )

        for href in ticket_hrefs:
            full_url = response.urljoin(href)
            if full_url in self.known_urls:
                continue
            yield response.follow(
                href,
                callback=self.parse_ticket,
                meta={"cookiejar": 1},
            )

        next_page_href = response.xpath(
            '//a[normalize-space(text())="Següent"]/@href'
        ).get()
        if next_page_href:
            yield response.follow(
                next_page_href,
                callback=self.parse,
                meta={"cookiejar": 1},
            )

    def _parse_header(self, response) -> tuple[str, str | None, str | None]:
        header_div = response.xpath('//div[contains(@class, "tabletextTiquet")]')

        subject = header_div.xpath("./a/text()").get(default="").strip()
        subject_match = re.split(r"\s+-\s+", subject, maxsplit=1)

        header_text = " ".join(header_div.xpath("./text()").getall())
        date_match = re.search(r"Creat:\s*([\d-]{10}\s[\d:]{5})", header_text)

        ticket_number = None
        if len(subject_match) == 2:
            ticket_number = subject_match[0].strip()
            subject = subject_match[1].strip()

        creation_date = None
        if date_match:
            parsed_date = datetime.strptime(date_match.group(1), "%d-%m-%Y %H:%M")
            creation_date = parsed_date.isoformat()

        return subject, ticket_number, creation_date

    def _parse_solicitant(self, response) -> str:
        solicitant = (
            response.xpath(
                '//div[contains(@class, "TitolAnidat") and contains(normalize-space(.), "Sol·licitant:")]//a/text()'
            )
            .get(default="")
            .strip()
        )
        if solicitant:
            return solicitant

        header_parts = response.xpath(
            '//div[contains(@class, "tabletextTiquet")]/text()'
        ).getall()
        for part in header_parts:
            cleaned = part.strip(" |\xa0\t\n\r")
            if cleaned and not cleaned.startswith(("Creat:", "Tancat:")):
                return cleaned
        return ""

    def parse_ticket(self, response):
        subject, ticket_number, creation_date = self._parse_header(response)
        solicitant = self._parse_solicitant(response)

        description_html = "".join(
            response.xpath(
                '//div[@class="caixa"][.//div[@class="Titol" and normalize-space(text())="Descripció"]]//div[contains(@class, "consultafck")]'
            ).getall()
        )

        comment_nodes = response.xpath('//div[contains(@class, "Comentari")]')
        filtered_comments = [
            node.get()
            for node in comment_nodes
            if "Notificació de creació de tiquet"
            not in "".join(node.xpath(".//text()").getall())
        ]
        comments_html = "".join(filtered_comments)

        html = f"<html><body><main><article>{description_html}{comments_html}</article></main></body></html>"

        extracted_text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
        )

        yield TicketItem(
            url=response.url,
            number=ticket_number,
            subject=subject,
            solicitant=solicitant,
            creation_date=creation_date,
            text=clean_ticket_text(extracted_text),
        )
