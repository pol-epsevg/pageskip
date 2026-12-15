import scrapy


class TicketItem(scrapy.Item):
    url = scrapy.Field()
    number = scrapy.Field()
    subject = scrapy.Field()
    solicitant = scrapy.Field()
    creation_date = scrapy.Field()
    text = scrapy.Field()
    content_hash = scrapy.Field()
    chunks = scrapy.Field()
