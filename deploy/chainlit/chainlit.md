# FRAG: fashion recommendations

Describe what you're looking for, and attach up to three photos (JPEG or PNG) if you like:
a piece you want to match, an outfit whose aesthetic you like, or yourself.

Examples:
- *Suggest a pair of trousers and a jacket that go with this shirt.*
- *Show me this dress in a more casual style.*
- *Three summer pieces in this colour palette.*

Each message is a full search over the product catalogue. Follow-up messages refine
the previous request ("make it red", "something cheaper").

## Please read: what to expect from this demo

**It is slow.** A reply usually takes **1 to 3 minutes**. Each message makes a dozen or
more model calls (understanding the request, looking at your photos, searching, checking
its own picks, explaining them), and the demo's model quota is small. Watch the steps
appear while you wait. If the demo was asleep, waking it adds about a minute or two.

**The catalogue is small, and it is a specific one.** The demo searches **10,000 photos
of about 2,500 designer clothing items** from a single season (Spring/Summer 2014),
123 brands, mostly **menswear (about 70%)**, at designer prices (the median is about $455).
What's in it:

| Category | Photos | | Category | Photos |
|---|---|---|---|---|
| Tops | 2,606 | | Skirts | 266 |
| Sweaters and sweatshirts | 1,381 | | Hats | 180 |
| Jackets and coats | 1,227 | | Jumpsuits | 49 |
| Pants | 1,186 | | Ties | 20 |
| Shirts | 878 | | Swimwear | 17 |
| Shorts | 869 | | Lingerie | 13 |
| Jeans | 657 | | Belts | 4 |
| Suits and blazers | 329 | | Dresses | 318 |

**Not in it:** shoes, bags, jewellery, sunglasses, scarves and most accessories. Asking for
them will return clothing, or fewer items than you asked for. Colours are mostly black,
white, grey and blue; vivid or unusual colours, and very specific styles, may only have a
close match, not an exact one.

**Results can be imperfect.** The agent picks from what exists, so a request the catalogue
can't satisfy gets the nearest items, and sometimes fewer than you asked for. That
reflects the small catalogue as much as the search.

**Limits.** **15 messages per person and 60 in total per day** (they reset at 00:00 UTC).
The demo sleeps after 30 minutes without a message, and a reply in progress is lost if it
stops. Your past chats are saved and can be reopened from the history.

**Privacy.** Your messages, the photos you attach and the recommendations are stored in
AWS (DynamoDB and S3) so your history works. Don't upload photos or details you wouldn't
want stored.
